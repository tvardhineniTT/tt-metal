"""Baseline perf for the CURRENT (eager) VibeVoice-1.5B TT inference path.

Measures device-only latency (model load + golden excluded), per-stage cost,
and the real-time factor (RTF = generated audio seconds / compute seconds).
This is the pre-optimize baseline; run() today is EAGER (no trace, no 2CQ,
no KV cache; the diffusion loop round-trips host<->device each DDPM step).
"""
import sys, time
import torch

sys.path.insert(0, "/local/ttuser/teja/tt-metal")
import ttnn
from models.demos.vibevoice_1_5b.tt import pipeline as P
from models.demos.vibevoice_1_5b.tt._golden import reference as R

SR = 24000
FRAME = 3200  # samples per acoustic frame (24kHz)


def sync(d):
    ttnn.synchronize_device(d)


def timed_run(pipe, inputs, tok, d):
    sync(d)
    t0 = time.perf_counter()
    out = pipe.run(inputs, tok, collect=False)
    sync(d)
    return out, time.perf_counter() - t0


def main():
    print("loading model + processor (CPU)...", flush=True)
    model = R.load_reference_model()
    processor = R.build_processor()
    tok = processor.tokenizer
    text = "Speaker 0: Hello there, this is VibeVoice running on a Tenstorrent Blackhole."
    base = R.make_inputs(processor, text, R.default_voice_sample())

    d = ttnn.open_device(device_id=0, l1_small_size=24576)
    try:

        def mk(N, S):
            i = dict(base)
            i["noises"] = R.make_noises(N + 2, int(model.config.acoustic_vae_dim))
            return i

        # ---- warm/compile (kernels cached) ----
        print("warming (compile)...", flush=True)
        pipe = P.VibeVoiceTTS(d, model, N=2, S=3)
        timed_run(pipe, mk(2, 3), tok, d)

        # ---- baseline configs ----
        for N, S in [(6, 5), (39, 20)]:
            pipe = P.VibeVoiceTTS(d, model, N=N, S=S)
            inp = mk(N, S)
            # median of a few runs for stability
            ts = []
            for _ in range(3):
                out, dt = timed_run(pipe, inp, tok, d)
                ts.append(dt)
            ts.sort()
            dt = ts[len(ts) // 2]
            frames = out["diff_count"]
            audio_s = frames * FRAME / SR
            rtf = audio_s / dt if dt else 0.0
            print(
                f"\n[N={N} S={S}] frames={frames}  device_latency={dt:.2f}s (median of {len(ts)})"
                f"  audio={audio_s:.2f}s  RTF={rtf:.3f}x  ({dt/max(frames,1):.3f}s/frame)",
                flush=True,
            )

        # ---- per-stage micro-timings at S=20 (one frame) ----
        print("\n--- per-stage (device-synced) ---", flush=True)
        pipe = P.VibeVoiceTTS(d, model, N=6, S=20)
        inp = mk(6, 20)
        embeds = pipe._prefill_embeds(inp)
        sync(d)
        t = time.perf_counter()
        h = pipe.qwen(inputs_embeds=embeds)
        sync(d)
        print(
            f"prefill LM (prompt, full-recompute): {time.perf_counter()-t:.3f}s  seq={int(embeds.shape[1])}", flush=True
        )
        import ttnn as _t

        Lh = int(h.shape[1])
        last2 = _t.reshape(_t.slice(h, [0, Lh - 1, 0], [1, Lh, pipe.hidden]), [1, pipe.hidden])
        sync(d)
        t = time.perf_counter()
        lat = pipe._sample_latent(last2, inp["noises"][0])
        sync(d)
        print(f"diffusion frame (S=20, on-device solver): {time.perf_counter()-t:.3f}s", flush=True)
        # lat is now a device-resident [1,64] tensor; scale + reshape on device
        scaled = _t.reshape(_t.subtract(_t.multiply(lat, 1.0 / pipe.scaling), pipe.bias), [1, pipe.acoustic_vae, 1])
        sync(d)
        t = time.perf_counter()
        au = pipe.decoder(scaled)
        sync(d)
        print(f"acoustic decode (vocode): {time.perf_counter()-t:.3f}s", flush=True)
        sync(d)
        t = time.perf_counter()
        _n, sem = pipe.semantic_model(au)
        sync(d)
        print(f"semantic encode: {time.perf_counter()-t:.3f}s", flush=True)
    finally:
        ttnn.close_device(d)


if __name__ == "__main__":
    main()
