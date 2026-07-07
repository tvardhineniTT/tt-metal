import os
import sys

import torch

import ttnn
from models.common.utility_functions import comp_pcc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pcc"))
from _reference_loader import load_reference_model

from models.demos.kokoro_82m._stubs.custom_s_t_f_t import build_stft_transform
from models.demos.kokoro_82m.tt import ops
from models.demos.kokoro_82m.tt import pipeline as P


def pcc(a, b, n):
    a = a.detach().float().reshape(-1)
    b = b.detach().float().reshape(-1)
    k = min(a.numel(), b.numel())
    v = comp_pcc(a[:k], b[:k], 0.95)[1]
    print(f"  {n}: pcc={v:.6f} maxabs={(a[:k]-b[:k]).abs().max():.4e}")
    return v


m = load_reference_model("hexgrad/Kokoro-82M").float().eval()
P.determinize_reference(m)
gen = m.decoder.generator
stft = gen.stft
torch.manual_seed(2)
wav = torch.randn(1, 4000) * 0.1
# HF transform internals
import torch.nn.functional as F

pad = stft.n_fft // 2
xp = F.pad(wav, (pad, pad), mode=stft.pad_mode).unsqueeze(1)
real_out = F.conv1d(xp, stft.weight_forward_real, stride=stft.hop_length)
imag_out = F.conv1d(xp, stft.weight_forward_imag, stride=stft.hop_length)
mag_hf = torch.sqrt(real_out**2 + imag_out**2 + 1e-14)
phase_hf = torch.atan2(imag_out, real_out)

dev = ttnn.open_device(device_id=0, l1_small_size=24576)
try:
    tf = build_stft_transform(dev, stft)
    mag, ph = tf(ops._const(dev, wav))
    pcc(mag_hf, ttnn.to_torch(mag), "mag")
    pcc(real_out, ttnn.to_torch(ttnn.transpose(mag, 1, 2)) * 0 + 0, "(skip)") if False else None
    pcc(phase_hf, ttnn.to_torch(ph), "phase(atan2)")
    # check real/imag directly by recomputing inside: use internals to get real/imag
    # Reconstruct via cos/sin identity to test atan2 roundtrip
    ph_t = ttnn.to_torch(ph)
    mag_t = ttnn.to_torch(mag)
    re_tt = mag_t * torch.cos(ph_t)
    im_tt = mag_t * torch.sin(ph_t)
    pcc(real_out, re_tt.transpose(1, 2) if re_tt.shape[1] != real_out.shape[1] else re_tt, "real via mag*cos(ph)")
    pcc(imag_out, im_tt.transpose(1, 2) if im_tt.shape[1] != imag_out.shape[1] else im_tt, "imag via mag*sin(ph)")
finally:
    ttnn.close_device(dev)
