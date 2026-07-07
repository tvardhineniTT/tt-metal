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
    msk = a.abs() > a.abs().mean() * 0.5
    from models.common.utility_functions import comp_pcc

    print(f"  {n}: ratio={ (b[msk]/a[msk]).mean():.5f} rel={(b-a).norm()/a.norm():.2e} pcc={comp_pcc(a,b,0.9)[1]:.6f}")


m = load_reference_model("hexgrad/Kokoro-82M").float().eval()
P.determinize_reference(m)
blk = m.predictor.F0[0]
torch.manual_seed(3)
C = 512
Tt = 334
x = torch.randn(1, C, Tt)
s = torch.randn(1, 128)
# HF internal
with torch.no_grad():
    n1 = blk.norm1(x, s)
    a1 = blk.actv(n1)
    c1 = blk.conv1(a1)
    n2 = blk.norm2(c1, s)
    a2 = blk.actv(n2)
    c2 = blk.conv2(a2)
    out_h = (c2 + x) * torch.rsqrt(torch.tensor(2.0))
dev = ttnn.open_device(device_id=0, l1_small_size=24576)
try:
    from models.demos.kokoro_82m._stubs.adain_res_blk1d import build as bb

    # rebuild internal pieces by calling the stub forward and also reimplement to probe
    fwd = bb(dev, blk)
    xt = ops._const(dev, x)
    st = ops._const(dev, s)
    out_t = fwd(xt, st)
    rr(out_h, ttnn.to_torch(out_t), "block_out")
    # probe norm1 alone using the stub's builder internals: replicate
    eps = 1e-5
    c = C
    fc_w_t = ops._const(dev, blk.norm1.fc.weight.detach().t())
    fc_b = ops._const(dev, blk.norm1.fc.bias.detach().reshape(1, -1))
    nw = ops._const(dev, blk.norm1.norm.weight.detach().reshape(1, -1, 1))
    nb = ops._const(dev, blk.norm1.norm.bias.detach().reshape(1, -1, 1))
    h = ttnn.linear(st, fc_w_t, bias=fc_b)
    gamma = ttnn.reshape(ttnn.slice(h, [0, 0], [1, c]), [1, c, 1])
    beta = ttnn.reshape(ttnn.slice(h, [0, c], [1, 2 * c]), [1, c, 1])
    nfr = float(Tt)
    mean = ttnn.multiply(ttnn.sum(xt, dim=2, keepdim=True), 1.0 / nfr)
    mx2 = ttnn.multiply(ttnn.sum(ttnn.multiply(xt, xt), dim=2, keepdim=True), 1.0 / nfr)
    var = ttnn.subtract(mx2, ttnn.multiply(mean, mean))
    xc = ttnn.subtract(xt, mean)
    nx = ttnn.multiply(xc, ttnn.rsqrt(ttnn.add(var, eps)))
    nx = ttnn.add(ttnn.multiply(nx, nw), nb)
    n1t = ttnn.add(ttnn.multiply(ttnn.add(gamma, 1.0), nx), beta)
    rr(n1, ttnn.to_torch(n1t), "norm1")
    # compare var/mean directly
    with torch.no_grad():
        mh = x.mean(dim=2, keepdim=True)
        vh = x.var(dim=2, keepdim=True, unbiased=False)
    rr(mh, ttnn.to_torch(mean), "mean")
    rr(vh, ttnn.to_torch(var), "var")
finally:
    ttnn.close_device(dev)
