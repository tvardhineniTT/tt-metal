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
vth = float(sg.voiced_threshold)
torch.manual_seed(1)
Lf = 140  # larger, closer to real pipeline
f0_frame = torch.rand(1, Lf) * 220 + 70

# HF golden sines (before merge)
f0u = gen.f0_upsamp(f0_frame[:, None]).transpose(1, 2)
with torch.no_grad():
    har_hf, uv_hf, _ = gen.m_source.l_sin_gen(f0u)  # [1,N,9]
    merge_hf, _, _ = gen.m_source(f0u)
N = Lf * up

dev = ttnn.open_device(device_id=0, l1_small_size=24576)
try:
    cc = ops.compute_config(dev)
    _DRAM = ttnn.DRAM_MEMORY_CONFIG
    harmonics = ops._const(dev, torch.arange(1, harm + 1).reshape(1, 1, harm))
    f0_fc = ops._const(dev, f0_frame.reshape(1, Lf, 1))
    fn = ttnn.multiply(f0_fc, harmonics)  # [1,Lf,9]
    rad = ttnn.multiply(fn, 1.0 / sr)
    rad = ttnn.subtract(rad, ttnn.floor(rad))  # frac(fn/sr)
    c = ttnn.multiply(rad, float(up))  # 300*rad  [1,Lf,9]
    fc = ttnn.subtract(c, ttnn.floor(c))  # frac(c)
    # test cumsum precision
    W = ttnn.cumsum(fc, dim=1)  # [1,Lf,9]
    W_torch = torch.cumsum(ttnn.to_torch(fc), dim=1)
    pcc(W_torch, ttnn.to_torch(W), "cumsum(fc) dev vs torch")
    w = ttnn.subtract(W, ttnn.floor(W))  # frac -> [0,1)

    def nup(x, s):
        B, L, C = [int(v) for v in x.shape]
        xr = ttnn.reshape(x, [B, L, 1, C])
        ones = ttnn.ones((1, 1, s, 1), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        xr = ttnn.multiply(xr, ones)
        return ttnn.reshape(xr, [B, L * s, C])

    def shift(x, d):
        B, L, C = [int(v) for v in x.shape]
        if d == -1:
            return ttnn.concat(
                [ttnn.slice(x, [0, 1, 0], [B, L, C]), ttnn.slice(x, [0, L - 1, 0], [B, L, C])],
                dim=1,
                memory_config=_DRAM,
            )
        return ttnn.concat(
            [ttnn.slice(x, [0, 0, 0], [B, 1, C]), ttnn.slice(x, [0, 0, 0], [B, L - 1, C])], dim=1, memory_config=_DRAM
        )

    r = torch.arange(up, dtype=torch.float32)
    t = (r + 0.5) / up - 0.5
    use_next = (t >= 0).float()
    w_up = nup(w, up)  # w_i broadcast [1,N,9]
    # boundary masks: HF clamps src to [0,Lf-1]; zero the extrapolation delta at edges
    mask_first = torch.ones(1, Lf, 1)
    mask_first[0, 0, 0] = 0.0  # zero prev-delta at frame 0
    mask_last = torch.ones(1, Lf, 1)
    mask_last[0, Lf - 1, 0] = 0.0  # zero next-delta at last frame
    cA = nup(ttnn.multiply(c, ops._const(dev, mask_first)), up)  # c_i (prev delta, t<0)
    cN = nup(ttnn.multiply(shift(c, -1), ops._const(dev, mask_last)), up)  # c_{i+1} (next delta, t>=0)
    un_t = ops._const(dev, use_next.repeat(Lf).reshape(1, N, 1))
    omn_t = ops._const(dev, (1.0 - use_next).repeat(Lf).reshape(1, N, 1))
    delta = ttnn.add(ttnn.multiply(un_t, cN), ttnn.multiply(omn_t, cA))
    t_t = ops._const(dev, t.repeat(Lf).reshape(1, N, 1))
    phi = ttnn.add(w_up, ttnn.multiply(t_t, delta))  # cycles
    phi = ttnn.subtract(phi, ttnn.floor(phi))  # frac -> [0,1)
    sines = ttnn.multiply(ttnn.sin(ttnn.multiply(phi, 2 * math.pi)), sine_amp)  # [1,N,9]
    f0_up = nup(f0_fc, up)
    uv = ttnn.typecast(ttnn.gt(f0_up, vth), ttnn.float32)
    sines = ttnn.multiply(sines, uv)
    pcc(har_hf, ttnn.to_torch(sines), "NEW sines vs HF")
    # merge
    l_linear = ops.build_linear(dev, gen.m_source.l_linear)
    merge = ttnn.tanh(l_linear(sines))
    pcc(merge_hf, ttnn.to_torch(merge), "NEW sine_merge vs HF")
finally:
    ttnn.close_device(dev)
