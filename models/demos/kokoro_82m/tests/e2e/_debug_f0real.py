import os
import sys

import torch

import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pcc"))
from _reference_loader import load_reference_model

from models.demos.kokoro_82m.tt import ops
from models.demos.kokoro_82m.tt import pipeline as P

m = load_reference_model("hexgrad/Kokoro-82M").float().eval()
P.determinize_reference(m)
input_ids, ref_s = P.build_input(m)
cap = {}


def hk(mod, args, out):
    cap["F0"], cap["N"] = args[1], args[2]


h = m.decoder.register_forward_hook(hk)
gold, gd = P.hf_reference_tts(m, input_ids, ref_s)
h.remove()
F0h = cap["F0"].reshape(-1)
Nh = cap["N"].reshape(-1)
dev = ttnn.open_device(device_id=0, l1_small_size=24576)
try:
    pipe = P.build_pipeline(dev, model=m)
    # replicate run_tts F0 computation
    s_style = ops.to_tt(dev, ref_s[:, 128:])
    T = input_ids.shape[-1]
    bert_dur = pipe.bert_fwd(input_ids)
    d_en = ttnn.transpose(pipe.bert_encoder(bert_dur), 1, 2)
    d = pipe.dur_enc_fwd(d_en, style=s_style)
    duration = pipe.prosody_fwd(d_en, style=s_style)
    dur_sig = ttnn.sum(ttnn.sigmoid(duration), dim=2)
    dur_host = ttnn.to_torch(dur_sig).float().reshape(-1)
    pred_dur = torch.round(dur_host).clamp(min=1).long()
    total = int(pred_dur.sum())
    aln = torch.zeros(T, total)
    c = 0
    for i in range(T):
        aln[i, c : c + int(pred_dur[i])] = 1
        c += int(pred_dur[i])
    aln_tt = ops._const(dev, aln.reshape(1, T, total))
    en = ttnn.matmul(
        ttnn.transpose(d, 1, 2),
        aln_tt,
        compute_kernel_config=ops.compute_config(dev),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    F0, N = pipe._f0n_train(en, s_style)
    F0t = ttnn.to_torch(F0).reshape(-1)
    Nt = ttnn.to_torch(N).reshape(-1)
    n = min(F0h.numel(), F0t.numel())
    a = F0h[:n]
    b = F0t[:n]
    r = b / a
    msk = a.abs() > a.abs().mean() * 0.3
    print("F0 ratio mean", r[msk].mean().item(), "std", r[msk].std().item())
    print("F0 rel", ((b - a).norm() / a.norm()).item())
    sr = 24000.0
    # audio-rate cumulative phase drift (x300 per frame)
    dcyc = torch.cumsum((b - a), 0) * 300 / sr
    print(
        "audio phase drift end (cycles)",
        dcyc[-1].item(),
        "max",
        dcyc.abs().max().item(),
        "=> rad",
        dcyc.abs().max().item() * 6.283,
    )
finally:
    ttnn.close_device(dev)
