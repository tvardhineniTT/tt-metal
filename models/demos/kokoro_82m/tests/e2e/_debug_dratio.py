import os
import sys

import torch

import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pcc"))
from _reference_loader import load_reference_model

from models.demos.kokoro_82m.tt import ops
from models.demos.kokoro_82m.tt import pipeline as P


def rr(a, b, n):
    a = a.detach().float().reshape(-1)
    b = b.detach().float().reshape(-1)
    k = min(a.numel(), b.numel())
    a = a[:k]
    b = b[:k]
    msk = a.abs() > a.abs().mean() * 0.3
    print(f"  {n}: ratio={ (b[msk]/a[msk]).mean():.5f} std={(b[msk]/a[msk]).std():.5f} rel={(b-a).norm()/a.norm():.2e}")


m = load_reference_model("hexgrad/Kokoro-82M").float().eval()
P.determinize_reference(m)
input_ids, ref_s = P.build_input(m)
s = ref_s[:, 128:]
T = input_ids.shape[-1]
il = torch.full((1,), T, dtype=torch.long)
tm = torch.gt(torch.arange(T).unsqueeze(0) + 1, il.unsqueeze(1))
with torch.no_grad():
    bert_h = m.bert(input_ids, attention_mask=(~tm).int())
    d_en_h = m.bert_encoder(bert_h).transpose(-1, -2)
    d_h = m.predictor.text_encoder(d_en_h, s, il, tm)
dev = ttnn.open_device(device_id=0, l1_small_size=24576)
try:
    pipe = P.build_pipeline(dev, model=m)
    ss = ops.to_tt(dev, s)
    bert_dur = pipe.bert_fwd(input_ids)
    rr(bert_h, ttnn.to_torch(bert_dur), "bert")
    d_en = ttnn.transpose(pipe.bert_encoder(bert_dur), 1, 2)
    rr(d_en_h, ttnn.to_torch(d_en), "d_en")
    d = pipe.dur_enc_fwd(d_en, style=ss)
    rr(d_h, ttnn.to_torch(d), "d (dur_enc)")
finally:
    ttnn.close_device(dev)
