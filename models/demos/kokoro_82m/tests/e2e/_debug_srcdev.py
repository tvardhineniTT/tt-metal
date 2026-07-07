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


def pcc(a, b, n):
    a = a.detach().float().reshape(-1)
    b = b.detach().float().reshape(-1)
    k = min(a.numel(), b.numel())
    v = comp_pcc(a[:k], b[:k], 0.95)[1]
    print(f"  {n}: pcc={v:.6f} maxabs={(a[:k]-b[:k]).abs().max():.4e}")
    return v


m = load_reference_model("hexgrad/Kokoro-82M").float().eval()
from models.demos.kokoro_82m.tt import pipeline as P

P.determinize_reference(m)
gen = m.decoder.generator
sg = gen.m_source.l_sin_gen
sr = float(sg.sampling_rate)
up = int(sg.upsample_scale)
harm = sg.harmonic_num + 1
sine_amp = float(sg.sine_amp)
torch.manual_seed(0)
Lf = 50
f0_frame = torch.rand(1, Lf) * 200 + 80

# torch golden phase_up and sin
harmonics = torch.arange(1, harm + 1).reshape(1, 1, harm).float()
fn = f0_frame.reshape(1, Lf, 1) * harmonics
rad = fn / sr
rad = rad - torch.floor(rad)
tri = torch.tril(torch.ones(Lf, Lf)).reshape(1, Lf, Lf)
phase = torch.matmul(tri, rad) * (2 * math.pi * up)


def nup(x, s):
    B, L, C = x.shape
    return x.reshape(B, L, 1, C).expand(B, L, s, C).reshape(B, L * s, C)


def shift(x, d):
    B, L, C = x.shape
    return (
        torch.cat([x[:, 1:, :], x[:, L - 1 : L, :]], 1) if d == -1 else torch.cat([x[:, 0:1, :], x[:, : L - 1, :]], 1)
    )


pA = nup(phase, up)
pN = nup(shift(phase, -1), up)
pP = nup(shift(phase, +1), up)
r = torch.arange(up).float()
t = (r + 0.5) / up - 0.5
un = (t >= 0).float()
omn = 1 - un
wc = torch.where(t >= 0, 1 - t, 1 + t)
wo = torch.where(t >= 0, t, -t)
N = Lf * up
neigh = un.repeat(Lf).reshape(1, N, 1) * pN + omn.repeat(Lf).reshape(1, N, 1) * pP
phase_up = wc.repeat(Lf).reshape(1, N, 1) * pA + wo.repeat(Lf).reshape(1, N, 1) * neigh
sin_gold = torch.sin(phase_up)

dev = ttnn.open_device(device_id=0, l1_small_size=24576)
try:
    cc = ops.compute_config(dev)
    # build phase on device same as pipeline
    harmonics_t = ops._const(dev, harmonics)
    f0_fc = ops._const(dev, f0_frame.reshape(1, Lf, 1))
    fn_t = ttnn.multiply(f0_fc, harmonics_t)
    rad_t = ttnn.multiply(fn_t, 1.0 / sr)
    rad_t = ttnn.subtract(rad_t, ttnn.floor(rad_t))
    tri_t = ttnn.reshape(ops._const(dev, torch.tril(torch.ones(Lf, Lf))), [1, Lf, Lf])
    phase_t = ttnn.matmul(tri_t, rad_t, compute_kernel_config=cc, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    phase_t = ttnn.multiply(phase_t, 2.0 * math.pi * up)
    pcc(phase, ttnn.to_torch(phase_t), "phase_frame(dev)")
    print("  phase max abs val:", phase.abs().max().item())
    # ttnn.sin on large phase
    s1 = ttnn.sin(phase_t)
    pcc(torch.sin(phase), ttnn.to_torch(s1), "sin(phase_frame) dev vs torch")
    # mod reduce then sin
    twopi = 2 * math.pi
    red = ttnn.subtract(phase_t, ttnn.multiply(ttnn.floor(ttnn.multiply(phase_t, 1.0 / twopi)), twopi))
    s2 = ttnn.sin(red)
    pcc(torch.sin(phase), ttnn.to_torch(s2), "sin(mod(phase_frame)) dev vs torch")
finally:
    ttnn.close_device(dev)
