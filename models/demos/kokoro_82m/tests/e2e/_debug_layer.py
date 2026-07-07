import math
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


def pc(a, b, n):
    a = a.detach().float().reshape(-1)
    b = b.detach().float().reshape(-1)
    k = min(a.numel(), b.numel())
    print(f"  {n}: pcc={comp_pcc(a[:k],b[:k],0.9)[1]:.6f} rel={(a[:k]-b[:k]).norm()/a[:k].norm():.2e}")


m = load_reference_model("hexgrad/Kokoro-82M").float().eval()
P.determinize_reference(m)
input_ids, ref_s = P.build_input(m)
lyr = m.bert.encoder.albert_layer_groups[0].albert_layers[0]
att = lyr.attention
torch.manual_seed(0)
T = 25
h = torch.randn(1, T, 768)
nh = att.num_attention_heads
hd = att.attention_head_size
scaling = att.scaling
with torch.no_grad():
    q = att.query(h).view(1, T, nh, hd).transpose(1, 2)
    k = att.key(h).view(1, T, nh, hd).transpose(1, 2)
    v = att.value(h).view(1, T, nh, hd).transpose(1, 2)
    scores = torch.matmul(q, k.transpose(-1, -2)) * scaling
    probs = torch.softmax(scores, dim=-1)
    ctx = torch.matmul(probs, v).transpose(1, 2).reshape(1, T, 768)
    dense = att.dense(ctx)
    attn = att.LayerNorm(h + dense)
    ffn = lyr.ffn(attn)
    import transformers.activations as A

    ffn_g = A.gelu_new(ffn)
    ffn_o = lyr.ffn_output(ffn_g)
    out = lyr.full_layer_layer_norm(ffn_o + attn)
dev = ttnn.open_device(device_id=0, l1_small_size=24576)
try:
    pipe = P.build_pipeline(dev, model=m)  # enables hp
    cc = ops.compute_config(dev)

    def lin(x, l):
        w = ops._const(dev, l.weight.detach().t())
        b = ops._const(dev, l.bias.detach().reshape(1, -1))
        return ttnn.linear(x, w, bias=b, compute_kernel_config=cc, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    ht = ops._const(dev, h)
    qt = lin(ht, att.query)
    pc(q.transpose(1, 2).reshape(1, T, 768), ttnn.to_torch(qt), "q")

    def sh(t):
        return ttnn.transpose(ttnn.reshape(t, (1, T, nh, hd)), 1, 2)

    qh = sh(qt)
    kh = sh(lin(ht, att.key))
    vh = sh(lin(ht, att.value))
    sc = ttnn.multiply(ttnn.matmul(qh, ttnn.transpose(kh, -2, -1), compute_kernel_config=cc), scaling)
    pc(scores, ttnn.to_torch(sc), "scores")
    mxs = ttnn.max(sc, dim=-1, keepdim=True)
    es = ttnn.exp(ttnn.subtract(sc, mxs))
    pr = ttnn.multiply(es, ttnn.reciprocal(ttnn.sum(es, dim=-1, keepdim=True)))
    pc(probs, ttnn.to_torch(pr), "probs")
    cx = ttnn.matmul(pr, vh, compute_kernel_config=cc)
    cx = ttnn.reshape(ttnn.transpose(cx, 1, 2), (1, T, 768))
    pc(ctx, ttnn.to_torch(cx), "ctx")
    dn = lin(cx, att.dense)
    pc(dense, ttnn.to_torch(dn), "dense")

    # layernorm
    def ln(x, l, eps):
        mean = ttnn.mean(x, dim=2, keepdim=True)
        xc = ttnn.subtract(x, mean)
        var = ttnn.mean(ttnn.multiply(xc, xc), dim=2, keepdim=True)
        xn = ttnn.multiply(xc, ttnn.rsqrt(ttnn.add(var, eps)))
        w = ops._const(dev, l.weight.detach().reshape(1, 1, -1))
        b = ops._const(dev, l.bias.detach().reshape(1, 1, -1))
        return ttnn.add(ttnn.multiply(xn, w), b)

    at_ = ln(ttnn.add(ht, dn), att.LayerNorm, 1e-12)
    pc(attn, ttnn.to_torch(at_), "attn(afterLN)")
    fn = lin(at_, lyr.ffn)
    c = math.sqrt(2 / math.pi)
    x3 = ttnn.multiply(ttnn.multiply(fn, fn), fn)
    inr = ttnn.multiply(ttnn.add(fn, ttnn.multiply(x3, 0.044715)), c)
    fg = ttnn.multiply(ttnn.multiply(fn, 0.5), ttnn.add(ttnn.tanh(inr), 1.0))
    fo = lin(fg, lyr.ffn_output)
    o = ln(ttnn.add(fo, at_), lyr.full_layer_layer_norm, 1e-12)
    pc(out, ttnn.to_torch(o), "out")
finally:
    ttnn.close_device(dev)
