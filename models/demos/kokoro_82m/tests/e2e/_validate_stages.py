"""Staged TT-vs-HF validator (debug harness, not a pytest)."""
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


def pcc(a, b, name):
    a = a.detach().float().reshape(-1)
    b = b.detach().float().reshape(-1)
    n = min(a.numel(), b.numel())
    ok, val = comp_pcc(a[:n], b[:n], 0.95)
    print(f"  [{'OK ' if ok else 'BAD'}] {name}: pcc={val}  shapes {tuple(a.shape)} vs {tuple(b.shape)}")
    return val


def hf_intermediates(m, input_ids, ref_s, speed=1.0):
    """Replicate forward_with_tokens capturing every stage (determinized)."""
    P.determinize_reference(m)
    T = input_ids.shape[-1]
    input_lengths = torch.full((1,), T, dtype=torch.long)
    text_mask = torch.arange(T).unsqueeze(0).expand(1, -1)
    text_mask = torch.gt(text_mask + 1, input_lengths.unsqueeze(1))
    with torch.no_grad():
        bert_dur = m.bert(input_ids, attention_mask=(~text_mask).int())
        d_en = m.bert_encoder(bert_dur).transpose(-1, -2)
        s = ref_s[:, 128:]
        d = m.predictor.text_encoder(d_en, s, input_lengths, text_mask)
        x, _ = m.predictor.lstm(d)
        duration = m.predictor.duration_proj(x)
        duration = torch.sigmoid(duration).sum(axis=-1) / speed
        pred_dur = torch.round(duration).clamp(min=1).long().squeeze()
        indices = torch.repeat_interleave(torch.arange(T), pred_dur)
        pred_aln = torch.zeros((T, indices.shape[0]))
        pred_aln[indices, torch.arange(indices.shape[0])] = 1
        pred_aln = pred_aln.unsqueeze(0)
        en = d.transpose(-1, -2) @ pred_aln
        F0_pred, N_pred = m.predictor.F0Ntrain(en, s)
        t_en = m.text_encoder(input_ids, input_lengths, text_mask)
        asr = t_en @ pred_aln
        audio = m.decoder(asr, F0_pred, N_pred, ref_s[:, :128]).squeeze()
    return dict(
        bert_dur=bert_dur,
        d_en=d_en,
        d=d,
        duration=duration,
        pred_dur=pred_dur,
        en=en,
        F0=F0_pred,
        N=N_pred,
        t_en=t_en,
        asr=asr,
        audio=audio,
        pred_aln=pred_aln,
        s=s,
    )


def main():
    import random

    m = load_reference_model("hexgrad/Kokoro-82M").float().eval()
    random.seed(0)
    T = 18
    ids = [0] + [random.randint(1, 177) for _ in range(T - 2)] + [0]
    input_ids = torch.LongTensor([ids])
    ref_s = torch.randn(1, 256)

    hf = hf_intermediates(m, input_ids, ref_s)
    print("HF pred_dur sum", int(hf["pred_dur"].sum()), "audio", tuple(hf["audio"].shape))

    dev = ttnn.open_device(device_id=0, l1_small_size=24576)
    try:
        pipe = P.build_pipeline(dev, model=m)
        s_style = ops.to_tt(dev, ref_s[:, 128:])
        dec_style = ops.to_tt(dev, ref_s[:, :128])

        # encode
        bert_dur = pipe.bert_fwd(input_ids)
        pcc(hf["bert_dur"], ttnn.to_torch(bert_dur), "bert_dur")
        d_en = ttnn.transpose(pipe.bert_encoder(bert_dur), 1, 2)
        pcc(hf["d_en"], ttnn.to_torch(d_en), "d_en")

        # prosody
        d = pipe.dur_enc_fwd(d_en, style=s_style)
        pcc(hf["d"], ttnn.to_torch(d), "d")
        duration = pipe.prosody_fwd(d_en, style=s_style)
        dur_sig = ttnn.sum(ttnn.sigmoid(duration), dim=2)
        pcc(hf["duration"], ttnn.to_torch(dur_sig), "duration_sum")
        pred_dur = torch.round(ttnn.to_torch(dur_sig).float().reshape(-1)).clamp(min=1).long()
        print("  pred_dur match:", bool((pred_dur == hf["pred_dur"]).all()), "sum", int(pred_dur.sum()))

        # use HF alignment for downstream isolation (same pred_dur if match)
        aln_tt = ops._const(dev, hf["pred_aln"].reshape(1, T, -1))
        en = ttnn.matmul(ttnn.transpose(d, 1, 2), aln_tt, compute_kernel_config=ops.compute_config(dev))
        pcc(hf["en"], ttnn.to_torch(en), "en")

        F0, N = pipe._f0n_train(en, s_style)
        pcc(hf["F0"], ttnn.to_torch(F0), "F0")
        pcc(hf["N"], ttnn.to_torch(N), "N")

        t_en = pipe.text_encoder_fwd(input_ids)
        pcc(hf["t_en"], ttnn.to_torch(t_en), "t_en")
        asr = ttnn.matmul(t_en, aln_tt, compute_kernel_config=ops.compute_config(dev))
        pcc(hf["asr"], ttnn.to_torch(asr), "asr")

        wav = pipe._decode(asr, F0, N, dec_style)
        pcc(hf["audio"], ttnn.to_torch(wav), "audio(e2e-decode)")
        print("MODULES INVOKED:", sorted(pipe.registry.invoked))
        missing = set(P.GRADUATED) - pipe.registry.invoked
        print("MISSING:", sorted(missing))
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
