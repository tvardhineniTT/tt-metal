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
    print(f"  {n}: pcc={v:.7f} rel={(a[:k]-b[:k]).norm()/a[:k].norm():.2e}")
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
    # HF F0Ntrain internals
    x_lstm, _ = pred.shared(en.transpose(-1, -2))  # [1,tot,512]
    F0h = x_lstm.transpose(-1, -2)
    for blk in pred.F0:
        F0h = blk(F0h, s)
    F0h = pred.F0_proj(F0h)
    Nh = x_lstm.transpose(-1, -2)
    for blk in pred.N:
        Nh = blk(Nh, s)
    Nh = pred.N_proj(Nh)

dev = ttnn.open_device(device_id=0, l1_small_size=24576)
try:
    pipe = P.build_pipeline(dev, model=m)
    ss = ops.to_tt(dev, s)
    en_tt = ops._const(dev, en)
    # shared LSTM
    xl = pipe.shared_lstm(ttnn.transpose(en_tt, 1, 2))
    pcc(x_lstm, ttnn.to_torch(xl), "shared_lstm")
    base = ttnn.transpose(xl, 1, 2)
    F0 = base
    for i, b in enumerate(pipe.F0_blocks):
        F0 = b(F0, ss)
    pcc(torch.cat([F0h], 0) if False else F0h_pre if False else F0h, ttnn.to_torch(pipe.F0_proj(F0)), "F0_final")
    # step through F0 blocks vs HF
    F0 = base
    F0hs = x_lstm.transpose(-1, -2)
    for i, (b, blk) in enumerate(zip(pipe.F0_blocks, pred.F0)):
        F0 = b(F0, ss)
        with torch.no_grad():
            F0hs = blk(F0hs, s)
        pcc(F0hs, ttnn.to_torch(F0), f"F0_block{i}")
finally:
    ttnn.close_device(dev)
