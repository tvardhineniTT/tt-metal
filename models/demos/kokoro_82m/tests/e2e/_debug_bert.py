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
    v = comp_pcc(a[:k], b[:k], 0.9)[1]
    print(f"  {n}: pcc={v:.7f} rel={(a[:k]-b[:k]).norm()/a[:k].norm():.2e}")
    return v


m = load_reference_model("hexgrad/Kokoro-82M").float().eval()
P.determinize_reference(m)
input_ids, ref_s = P.build_input(m)
T = input_ids.shape[-1]
print("T =", T)
il = torch.full((1,), T, dtype=torch.long)
tm = torch.gt(torch.arange(T).unsqueeze(0) + 1, il.unsqueeze(1))
with torch.no_grad():
    emb_h = m.bert.embeddings(input_ids)
    bert_h = m.bert(input_ids, attention_mask=(~tm).int())
    # per-layer via encoder
    hmap = m.bert.encoder.embedding_hidden_mapping_in(emb_h)
    lg = m.bert.encoder.albert_layer_groups[0]
    layer1_h = lg.albert_layers[0](hmap, None)[0]
dev = ttnn.open_device(device_id=0, l1_small_size=24576)
try:
    pipe = P.build_pipeline(dev, model=m)
    from models.demos.kokoro_82m._stubs.albert_embeddings import build as be
    from models.demos.kokoro_82m._stubs.albert_layer import build as bl
    from models.demos.kokoro_82m._stubs.albert_transformer import build as bt

    emb_fwd = be(dev, m.bert.embeddings)
    emb = emb_fwd(input_ids)
    pcc(emb_h, ttnn.to_torch(emb), "embeddings")
    # transformer: up-proj + layers
    tr = bt(dev, m.bert.encoder)
    out = tr(emb)
    pcc(bert_h, ttnn.to_torch(out), "transformer(bert)")
    # single layer check
    lyr = bl(dev, m.bert.encoder.albert_layer_groups[0].albert_layers[0])
    h0 = ops._const(dev, hmap)
    l0 = lyr(h0)
    pcc(layer1_h, ttnn.to_torch(l0), "layer0(from HF hmap)")
finally:
    ttnn.close_device(dev)
