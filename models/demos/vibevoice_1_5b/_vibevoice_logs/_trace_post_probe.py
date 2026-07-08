"""Phase 3 validation: the WHOLE post-LM per-frame chain
    cond,noise -> [S-step diffusion loop] -> latent -> vocode -> semantic -> connectors -> feedback
must be capturable as ONE trace and replay correctly for different (cond, noise) inputs.

Reference  : the eager chain (exactly as VibeVoiceTTS.run() runs it).
Under test : the same chain captured ONCE as a trace, replayed for 3 (cond, noise) pairs via
             resident cond/noise buffers (host->device staging + execute_trace, no device alloc).

Gate: PCC(traced_feedback, eager_feedback) >= 0.99 and PCC(traced_audio, eager_audio) >= 0.99
for every replay, and no hang.
"""
import sys

import torch

sys.path.insert(0, "/local/ttuser/teja/tt-metal")
import ttnn
from models.demos.vibevoice_1_5b.tt import pipeline as P
from models.demos.vibevoice_1_5b.tt._golden import reference as R

_TILE = ttnn.TILE_LAYOUT
_DRAM = ttnn.DRAM_MEMORY_CONFIG
NREP, S = 3, 5


def _pcc(a, b):
    a, b = a.flatten().float(), b.flatten().float()
    n = min(a.shape[0], b.shape[0])
    return float(torch.corrcoef(torch.stack([a[:n], b[:n]]))[0, 1])


def _stage(host, buf):
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(host.float().contiguous(), dtype=ttnn.float32, layout=_TILE), buf)


def main():
    model = R.load_reference_model()
    device = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=250_000_000)
    try:
        pipe = P.VibeVoiceTTS(device, model, N=NREP + 2, S=S)
        H, AV = pipe.hidden, pipe.acoustic_vae
        pipe._dpm_schedule(S)  # warm the schedule cache (resident constants)

        torch.manual_seed(0)
        conds = [torch.randn(1, H) * 0.1 for _ in range(NREP)]
        noises = [torch.randn(1, AV) * 0.1 for _ in range(NREP)]

        def post(cond_tt, noise_tt):
            latent = pipe._sample_latent(cond_tt, noise_tt)  # [1,64]
            scaled = ttnn.reshape(ttnn.subtract(ttnn.multiply(latent, 1.0 / pipe.scaling), pipe.bias), [1, AV, 1])
            audio = pipe.decoder(scaled)  # [1,1,3200]
            _none, semantic = pipe.semantic_model(audio)  # [1,1,128]
            a_emb = pipe.acoustic_conn(ttnn.reshape(latent, [1, 1, AV]))
            s_emb = pipe.semantic_conn(semantic)
            feedback = ttnn.add(a_emb, s_emb)  # [1,1,1536]
            return feedback, audio

        # ---------- reference: eager ----------
        eager = []
        for r in range(NREP):
            fb, au = post(P._tt(conds[r], device=device), P._tt(noises[r], device=device))
            eager.append((ttnn.to_torch(fb).float(), ttnn.to_torch(au).float()))

        # ---------- under test: traced ----------
        cond_b = P._tt(torch.zeros(1, H), device=device)
        noise_b = P._tt(torch.zeros(1, AV), device=device)
        fb_b = P._tt(torch.zeros(1, 1, H), device=device)
        au_b = P._tt(torch.zeros(1, 1, 3200), device=device)

        def step():
            fb, au = post(cond_b, noise_b)
            ttnn.copy(fb, fb_b)
            ttnn.copy(au, au_b)

        _stage(conds[0], cond_b)
        _stage(noises[0], noise_b)
        step()  # compile
        ttnn.synchronize_device(device)
        tid = ttnn.begin_trace_capture(device, cq_id=0)
        step()
        ttnn.end_trace_capture(device, tid, cq_id=0)

        traced = []
        for r in range(NREP):
            _stage(conds[r], cond_b)
            _stage(noises[r], noise_b)
            ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
            traced.append((ttnn.to_torch(fb_b).float(), ttnn.to_torch(au_b).float()))
        ttnn.release_trace(device, tid)

        ok = True
        for r in range(NREP):
            pfb = _pcc(traced[r][0], eager[r][0])
            pau = _pcc(traced[r][1], eager[r][1])
            g = pfb >= 0.99 and pau >= 0.99
            ok = ok and g
            print(f"rep {r}: PCC feedback={pfb:.6f} audio={pau:.6f}  OK={g}", flush=True)
        print(f"PHASE3_TRACE_POST {'PASS' if ok else 'FAIL'}", flush=True)
    finally:
        ttnn.close_device(device)


if __name__ == "__main__":
    main()
