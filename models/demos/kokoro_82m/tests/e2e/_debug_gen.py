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
    v = comp_pcc(a[:k], b[:k], 0.95)[1]
    print(f"  {n}: pcc={v:.5f} shapes {tuple(a.shape)} {tuple(b.shape)}")
    return v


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
il = torch.full((1,), T, dtype=torch.long)
tm = torch.gt(torch.arange(T).unsqueeze(0) + 1, il.unsqueeze(1))
gen = m.decoder.generator
with torch.no_grad():
    bert = m.bert(input_ids, attention_mask=(~tm).int())
    d_en = m.bert_encoder(bert).transpose(-1, -2)
    d = m.predictor.text_encoder(d_en, s, il, tm)
    x0, _ = m.predictor.lstm(d)
    pd = torch.round(torch.sigmoid(m.predictor.duration_proj(x0)).sum(-1)).clamp(min=1).long().squeeze()
    idx = torch.repeat_interleave(torch.arange(T), pd)
    aln = torch.zeros((T, idx.shape[0]))
    aln[idx, torch.arange(idx.shape[0])] = 1
    aln = aln.unsqueeze(0)
    en = d.transpose(-1, -2) @ aln
    F0h, Nh = m.predictor.F0Ntrain(en, s)
    t_en = m.text_encoder(input_ids, il, tm)
    asrh = t_en @ aln
    # capture gen input x
    cap = {}
    h = gen.register_forward_pre_hook(lambda mo, args: cap.update(x=args[0], s=args[1], f0=args[2]))
    audioh = m.decoder(asrh, F0h, Nh, ds).squeeze()
    h.remove()
    genx, gens, genf0 = cap["x"], cap["s"], cap["f0"]
    # manual HF generator internals
    f0u = gen.f0_upsamp(genf0[:, None]).transpose(1, 2)  # [1,N,1]
    har_source, noi, uv = gen.m_source(f0u)
    har_source_sq = har_source.transpose(1, 2).squeeze(1)  # [1,N]
    har_spec, har_phase = gen.stft.transform(har_source_sq)
    har = torch.cat([har_spec, har_phase], dim=1)

print(
    "genx",
    tuple(genx.shape),
    "genf0",
    tuple(genf0.shape),
    "har_source",
    tuple(har_source_sq.shape),
    "har",
    tuple(har.shape),
)

dev = ttnn.open_device(device_id=0, l1_small_size=24576)
try:
    pipe = P.build_pipeline(dev, model=m)
    ss = ops.to_tt(dev, gens)
    # TT source
    tt_src = pipe.__src_dbg__ if hasattr(pipe, "__src_dbg__") else None
    from models.demos.kokoro_82m.tt.pipeline import _build_source

    src = _build_source(dev, gen)
    har_source_tt = src(genf0, pipe.registry)  # [1,N]
    pcc(har_source_sq, ttnn.to_torch(har_source_tt), "har_source")
    # STFT transform
    from models.demos.kokoro_82m._stubs.custom_s_t_f_t import build_stft_transform

    stft_t = build_stft_transform(dev, gen.stft)
    hs, hp = stft_t(har_source_tt)
    pcc(har_spec, ttnn.to_torch(hs), "har_spec")
    pcc(har_phase, ttnn.to_torch(hp), "har_phase")
    # full generator
    wav = pipe.generator(genx, ss, genf0)
    pcc(audioh, ttnn.to_torch(wav), "generator")
finally:
    ttnn.close_device(dev)
