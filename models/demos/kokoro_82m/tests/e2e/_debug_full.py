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
input_ids, ref_s = P.build_input(m)  # REAL input (same as e2e test)
s = ref_s[:, 128:]
ds = ref_s[:, :128]
T = input_ids.shape[-1]
il = torch.full((1,), T, dtype=torch.long)
tm = torch.gt(torch.arange(T).unsqueeze(0) + 1, il.unsqueeze(1))
pred = m.predictor
with torch.no_grad():
    bert = m.bert(input_ids, attention_mask=(~tm).int())
    d_en_h = m.bert_encoder(bert).transpose(-1, -2)
    d_h = pred.text_encoder(d_en_h, s, il, tm)
    x0, _ = pred.lstm(d_h)
    pd = torch.round(torch.sigmoid(pred.duration_proj(x0)).sum(-1)).clamp(min=1).long().squeeze()
    idx = torch.repeat_interleave(torch.arange(T), pd)
    aln = torch.zeros((T, idx.shape[0]))
    aln[idx, torch.arange(idx.shape[0])] = 1
    aln = aln.unsqueeze(0)
    en_h = d_h.transpose(-1, -2) @ aln
    F0_h, N_h = pred.F0Ntrain(en_h, s)
    t_en_h = m.text_encoder(input_ids, il, tm)
    asr_h = t_en_h @ aln

dev = ttnn.open_device(device_id=0, l1_small_size=24576)
try:
    pipe = P.build_pipeline(dev, model=m)
    ss = ops.to_tt(dev, s)
    bert_dur = pipe.bert_fwd(input_ids)
    d_en = ttnn.transpose(pipe.bert_encoder(bert_dur), 1, 2)
    pcc(d_en_h, ttnn.to_torch(d_en), "d_en(bert)")
    d = pipe.dur_enc_fwd(d_en, style=ss)
    pcc(d_h, ttnn.to_torch(d), "d (duration_encoder)")
    t_en = pipe.text_encoder_fwd(input_ids)
    pcc(t_en_h, ttnn.to_torch(t_en), "t_en (text_encoder)")
    # use HF alignment for apples-to-apples
    aln_tt = ops._const(dev, aln)
    en = ttnn.matmul(
        ttnn.transpose(d, 1, 2),
        aln_tt,
        compute_kernel_config=ops.compute_config(dev),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    pcc(en_h, ttnn.to_torch(en), "en")
    F0, N = pipe._f0n_train(en, ss)
    pcc(F0_h, ttnn.to_torch(F0), "F0 (full TT en)")
    pcc(N_h, ttnn.to_torch(N), "N")
    with torch.no_grad():
        audio_h = m.decoder(asr_h, F0_h, N_h, ds).squeeze()
    dss = ops.to_tt(dev, ds)
    asr_tt = ops._const(dev, asr_h)
    wav_ttf0 = pipe._decode(asr_tt, F0, N, dss)
    pcc(audio_h, ttnn.to_torch(wav_ttf0), "WAVEFORM (TT F0/N, HF asr)")
    wav_hff0 = pipe._decode(asr_tt, ops._const(dev, F0_h), ops._const(dev, N_h), dss)
    pcc(audio_h, ttnn.to_torch(wav_hff0), "WAVEFORM (HF F0/N, HF asr)")
finally:
    ttnn.close_device(dev)
