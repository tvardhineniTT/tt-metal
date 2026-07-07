import os
import sys

import torch

import ttnn
from models.common.utility_functions import comp_pcc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pcc"))
from _reference_loader import load_reference_model

from models.demos.kokoro_82m.tt import ops
from models.demos.kokoro_82m.tt import pipeline as P


def pcc(a, b, n):
    a = a.detach().float().reshape(-1)
    b = b.detach().float().reshape(-1)
    k = min(a.numel(), b.numel())
    print(f"  {n}: pcc={comp_pcc(a[:k],b[:k],0.95)[1]:.5f} {tuple(a.shape)} vs {tuple(b.shape)}")


m = load_reference_model("hexgrad/Kokoro-82M").float().eval()
P.determinize_reference(m)
import random

random.seed(0)
T = 18
ids = [0] + [random.randint(1, 177) for _ in range(T - 2)] + [0]
input_ids = torch.LongTensor([ids])
ref_s = torch.randn(1, 256)
s = ref_s[:, 128:]
ds = ref_s[:, :128]

# HF forward to get asr,F0,N + capture decoder internals
cap = {}
dec = m.decoder
gen = dec.generator


def add_hook(mod, name):
    def f(mo, i, o):
        cap[name] = (i, o)

    mod.register_forward_hook(f)


add_hook(dec.encode, "encode")
[add_hook(b, f"decode{i}") for i, b in enumerate(dec.decode)]
add_hook(gen, "gen")
add_hook(gen.stft, "stft")
add_hook(gen.m_source, "msource")
add_hook(gen.conv_post, "convpost")
input_lengths = torch.full((1,), T, dtype=torch.long)
tm = torch.gt(torch.arange(T).unsqueeze(0) + 1, input_lengths.unsqueeze(1))
with torch.no_grad():
    bert = m.bert(input_ids, attention_mask=(~tm).int())
    d_en = m.bert_encoder(bert).transpose(-1, -2)
    d = m.predictor.text_encoder(d_en, s, input_lengths, tm)
    x0, _ = m.predictor.lstm(d)
    pd = torch.round(torch.sigmoid(m.predictor.duration_proj(x0)).sum(-1)).clamp(min=1).long().squeeze()
    idx = torch.repeat_interleave(torch.arange(T), pd)
    aln = torch.zeros((T, idx.shape[0]))
    aln[idx, torch.arange(idx.shape[0])] = 1
    aln = aln.unsqueeze(0)
    en = d.transpose(-1, -2) @ aln
    F0h, Nh = m.predictor.F0Ntrain(en, s)
    t_en = m.text_encoder(input_ids, input_lengths, tm)
    asrh = t_en @ aln
    audioh = dec(asrh, F0h, Nh, ds).squeeze()
print("shapes asr", tuple(asrh.shape), "F0", tuple(F0h.shape), "gen_in x", tuple(cap["gen"][0][0].shape))

dev = ttnn.open_device(device_id=0, l1_small_size=24576)
try:
    pipe = P.build_pipeline(dev, model=m)
    ss = ops.to_tt(dev, s)
    dss = ops.to_tt(dev, ds)
    asr_tt = ops._const(dev, asrh)
    F0_tt = ops._const(dev, F0h)
    N_tt = ops._const(dev, Nh)
    # decoder internals with HF inputs
    F0c = pipe.F0_conv(ttnn.reshape(F0_tt, [1, 1, int(F0h.shape[-1])]))
    Nc = pipe.N_conv(ttnn.reshape(N_tt, [1, 1, int(Nh.shape[-1])]))
    xcat = ttnn.concat([asr_tt, F0c, Nc], dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    xenc = pipe.dec_encode(xcat, dss)
    pcc(cap["encode"][1], ttnn.to_torch(xenc), "encode")
    asr_res = pipe.asr_res(asr_tt)
    xx = xenc
    res = True
    for i, block in enumerate(pipe.dec_decode):
        if res:
            xx = ttnn.concat([xx, asr_res, F0c, Nc], dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        xx = block(xx, dss)
        res = res and (int(xx.shape[1]) != 512)
        pcc(cap[f"decode{i}"][1], ttnn.to_torch(xx), f"decode{i}")
    # generator with HF gen input
    genx = ops._const(dev, cap["gen"][0][0])
    genf0 = ops._const(dev, cap["gen"][0][2])
    # source standalone
    har_tt = pipe.generator.__wrapped_source__(genf0) if hasattr(pipe.generator, "__wrapped_source__") else None
    wav = pipe.generator(genx, ss, genf0)
    pcc(cap["gen"][1], ttnn.to_torch(wav), "generator(HFin)")
    # full decode with HF F0/N/asr
    wav2 = pipe._decode(asr_tt, F0_tt, N_tt, dss)
    pcc(audioh, ttnn.to_torch(wav2), "decode(HFin)")
finally:
    ttnn.close_device(dev)
