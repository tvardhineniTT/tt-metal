import os
import sys

import torch

import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pcc"))
from _reference_loader import load_reference_model

from models.demos.kokoro_82m.tt import ops
from models.demos.kokoro_82m.tt import pipeline as P

m = load_reference_model("hexgrad/Kokoro-82M").float().eval()
P.determinize_reference(m)
import random

random.seed(0)
T = 18
ids = [0] + [random.randint(1, 177) for _ in range(T - 2)] + [0]
input_ids = torch.LongTensor([ids])
ref_s = torch.randn(1, 256)
s = ref_s[:, 128:]
il = torch.full((1,), T, dtype=torch.long)
tm = torch.gt(torch.arange(T).unsqueeze(0) + 1, il.unsqueeze(1))
pred = m.predictor
with torch.no_grad():
    bert = m.bert(input_ids, attention_mask=(~tm).int())
    d_en = m.bert_encoder(bert).transpose(-1, -2)
    d = pred.text_encoder(d_en, s, il, tm)
    x0, _ = pred.lstm(d)
    pd = torch.round(torch.sigmoid(pred.duration_proj(x0)).sum(-1)).clamp(min=1).long().squeeze()
    idx = torch.repeat_interleave(torch.arange(T), pd)
    aln = torch.zeros((T, idx.shape[0]))
    aln[idx, torch.arange(idx.shape[0])] = 1
    aln = aln.unsqueeze(0)
    en = d.transpose(-1, -2) @ aln
    F0h, Nh = pred.F0Ntrain(en, s)
F0h = F0h.reshape(-1)
dev = ttnn.open_device(device_id=0, l1_small_size=24576)
try:
    pipe = P.build_pipeline(dev, model=m)
    ss = ops.to_tt(dev, s)
    en_tt = ops._const(dev, en)
    F0, N = pipe._f0n_train(en_tt, ss)
    F0t = ttnn.to_torch(F0).reshape(-1)
    n = min(F0h.numel(), F0t.numel())
    a = F0h[:n]
    b = F0t[:n]
    err = b - a
    print("F0 mean HF", a.mean().item(), "TT", b.mean().item())
    print("ratio mean(TT/HF)", (b / a).mean().item(), "std", (b / a).std().item())
    print("abs err mean", err.abs().mean().item(), "max", err.abs().max().item())
    print("rel err rms", (err.norm() / a.norm()).item())
    # cumulative cycle difference (phase drift proxy): cumsum(f0)/sr
    sr = 24000.0
    cyc_h = torch.cumsum(a, 0) / sr
    cyc_t = torch.cumsum(b, 0) / sr
    d_cyc = cyc_t - cyc_h
    print("cumulative cycle drift: end", d_cyc[-1].item(), "max abs", d_cyc.abs().max().item())
    print("  (>0.25 cycle => decorrelated tail)")
    # first 12 values
    print("HF F0[:12]", [round(x, 2) for x in a[:12].tolist()])
    print("TT F0[:12]", [round(x, 2) for x in b[:12].tolist()])
finally:
    ttnn.close_device(dev)
