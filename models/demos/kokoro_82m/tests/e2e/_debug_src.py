import math
import os
import sys

import torch
import torch.nn.functional as F

from models.common.utility_functions import comp_pcc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pcc"))
from _reference_loader import load_reference_model


def pcc(a, b, n):
    a = a.detach().float().reshape(-1)
    b = b.detach().float().reshape(-1)
    k = min(a.numel(), b.numel())
    v = comp_pcc(a[:k], b[:k], 0.95)[1]
    print(f"  {n}: pcc={v:.6f} maxabs={ (a[:k]-b[:k]).abs().max():.4e}")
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
print("sr", sr, "up", up, "harm", harm, "sine_amp", sine_amp, "vth", vth)

torch.manual_seed(0)
Lf = 50
f0_frame = torch.rand(1, Lf) * 200 + 80  # [1,Lf]

# ===== HF path =====
f0u = gen.f0_upsamp(f0_frame[:, None]).transpose(1, 2)  # [1,N,1]
with torch.no_grad():
    har_hf, uv_hf, _ = gen.m_source.l_sin_gen(f0u)  # sines [1,N,9]
    merge_hf, _, uv2 = gen.m_source(f0u)  # [1,N,1]
N = f0u.shape[1]
print("N", N)

# ===== torch reimpl of TT algorithm =====
harmonics = torch.arange(1, harm + 1).reshape(1, 1, harm).float()
f0_fc = f0_frame.reshape(1, Lf, 1)
fn = f0_fc * harmonics  # [1,Lf,9]
rad = fn / sr
rad = rad - torch.floor(rad)  # (fn/sr)%1 frame rate
tri = torch.tril(torch.ones(Lf, Lf)).reshape(1, Lf, Lf)
phase = torch.matmul(tri, rad)  # cumsum [1,Lf,9]
phase = phase * (2 * math.pi * up)


def nearest_up(x, s):
    B, L, C = x.shape
    return x.reshape(B, L, 1, C).expand(B, L, s, C).reshape(B, L * s, C)


def shift(x, d):
    B, L, C = x.shape
    if d == -1:
        return torch.cat([x[:, 1:, :], x[:, L - 1 : L, :]], dim=1)
    return torch.cat([x[:, 0:1, :], x[:, : L - 1, :]], dim=1)


pA = nearest_up(phase, up)
pN = nearest_up(shift(phase, -1), up)
pP = nearest_up(shift(phase, +1), up)
r = torch.arange(up, dtype=torch.float32)
t = (r + 0.5) / up - 0.5
use_next = (t >= 0).float()
omn = 1 - use_next
wc = torch.where(t >= 0, 1 - t, 1 + t)
wo = torch.where(t >= 0, t, -t)
wc_t = wc.repeat(Lf).reshape(1, N, 1)
wo_t = wo.repeat(Lf).reshape(1, N, 1)
un_t = use_next.repeat(Lf).reshape(1, N, 1)
omn_t = omn.repeat(Lf).reshape(1, N, 1)
neigh = un_t * pN + omn_t * pP
phase_up = wc_t * pA + wo_t * neigh
sines_tt = torch.sin(phase_up) * sine_amp
f0_up = nearest_up(f0_frame.reshape(1, Lf, 1), up)  # [1,N,1]
uv_tt = (f0_up > vth).float()
sines_tt = sines_tt * uv_tt

print("=== compare sines (before merge) ===")
pcc(har_hf, sines_tt, "sines")
print("=== compare phase upsample directly: HF _f02sine phase vs tt phase_up ===")
# recompute HF _f02sine internal phase
fn_hf = torch.multiply(f0u, torch.FloatTensor([[range(1, harm + 1)]]))  # [1,N,9]
rad_hf = (fn_hf / sr) % 1
rad_hf_d = F.interpolate(rad_hf.transpose(1, 2), scale_factor=1 / up, mode="linear").transpose(1, 2)
phase_hf = torch.cumsum(rad_hf_d, dim=1) * 2 * math.pi
phase_hf_u = F.interpolate(phase_hf.transpose(1, 2) * up, scale_factor=up, mode="linear").transpose(1, 2)
pcc(phase_hf_u, phase_up, "phase_up")
pcc(rad_hf_d, rad, "rad_frame")
pcc(phase_hf, phase, "phase_frame(scaled?)")
print("phase_hf[0,:3,0]", phase_hf[0, :3, 0], "phase_tt/300", phase[0, :3, 0] / up)
