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

# HF F0Ntrain capture
cap = {}
pred = m.predictor


def cap_en():
    input_lengths = torch.full((1,), T, dtype=torch.long)
    tm = torch.gt(torch.arange(T).unsqueeze(0) + 1, input_lengths.unsqueeze(1))
    with torch.no_grad():
        bert = m.bert(input_ids, attention_mask=(~tm).int())
        d_en = m.bert_encoder(bert).transpose(-1, -2)
        d = pred.text_encoder(d_en, s, input_lengths, tm)
        x, _ = pred.lstm(d)
        dur = torch.sigmoid(pred.duration_proj(x)).sum(-1)
        pd = torch.round(dur).clamp(min=1).long().squeeze()
        idx = torch.repeat_interleave(torch.arange(T), pd)
        aln = torch.zeros((T, idx.shape[0]))
        aln[idx, torch.arange(idx.shape[0])] = 1
        aln = aln.unsqueeze(0)
        en = d.transpose(-1, -2) @ aln
    return en, aln


en, aln = cap_en()
with torch.no_grad():
    xs, _ = pred.shared(en.transpose(-1, -2))
    cap["shared"] = xs
    F0 = xs.transpose(-1, -2)
    for i, b in enumerate(pred.F0):
        F0 = b(F0, s)
        cap[f"F0_{i}"] = F0
    cap["F0_proj"] = pred.F0_proj(F0)

dev = ttnn.open_device(device_id=0, l1_small_size=24576)
try:
    pipe = P.build_pipeline(dev, model=m)
    ss = ops.to_tt(dev, s)
    en_tt = ops._const(dev, en.reshape(1, 640, -1))
    x = pipe.shared_lstm(ttnn.transpose(en_tt, 1, 2))
    pcc(cap["shared"], ttnn.to_torch(x), "shared_lstm")
    F0 = ttnn.transpose(x, 1, 2)
    for i, b in enumerate(pipe.F0_blocks):
        F0 = b(F0, ss)
        pcc(cap[f"F0_{i}"], ttnn.to_torch(F0), f"F0_block{i}")
    F0p = pipe.F0_proj(F0)
    pcc(cap["F0_proj"], ttnn.to_torch(F0p), "F0_proj")
finally:
    ttnn.close_device(dev)
