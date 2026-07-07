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


def pcc(a, b):
    a = a.detach().float().reshape(-1)
    b = b.detach().float().reshape(-1)
    k = min(a.numel(), b.numel())
    return comp_pcc(a[:k], b[:k], 0.95)[1]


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
    audioh = dec_a = m.decoder(asrh, F0h, Nh, ds).squeeze()

dev = ttnn.open_device(device_id=0, l1_small_size=24576)
try:
    pipe = P.build_pipeline(dev, model=m)
    ss = ops.to_tt(dev, s)
    dss = ops.to_tt(dev, ds)
    en_tt = ops._const(dev, en)
    asr_tt = ops._const(dev, asrh)
    # F0 from perfect HF en, via TT F0Ntrain:
    F0, N = pipe._f0n_train(en_tt, ss)
    print("F0(HFen) pcc", pcc(F0h, ttnn.to_torch(F0)), "N", pcc(Nh, ttnn.to_torch(N)))
    wav = pipe._decode(asr_tt, F0, N, dss)
    print("audio (TT F0 from HF en, HF asr):", pcc(audioh, ttnn.to_torch(wav)))
    # audio with perfect HF F0/N but TT everything in decode:
    wav2 = pipe._decode(asr_tt, ops._const(dev, F0h), ops._const(dev, Nh), dss)
    print("audio (HF F0/N/asr):", pcc(audioh, ttnn.to_torch(wav2)))
finally:
    ttnn.close_device(dev)
