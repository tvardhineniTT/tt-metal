"""Final RTF bench: eager generation vs the traced generation loop (Phases 1-5).

Times end-to-end generation of N diffusion frames (prefill + per-frame loop) in each mode, on
device, best-of-3 after a warm-up. Reports per-frame latency and RTF = wall / audio_seconds
(audio_seconds = N*3200/24000). No golden (speed only). The traced path's one-time capture cost is
reported separately (amortized over repeated generations).
"""
import sys
import time

import torch

sys.path.insert(0, "/local/ttuser/teja/tt-metal")
import ttnn
from models.demos.vibevoice_1_5b._stubs.qwen2_decoder_layer import build as build_layer
from models.demos.vibevoice_1_5b.tt import pipeline as P
from models.demos.vibevoice_1_5b.tt._golden import reference as R

_TILE = ttnn.TILE_LAYOUT
_DRAM = ttnn.DRAM_MEMORY_CONFIG
N, S = 39, 20
SR, CHUNK = 24000, 3200


def _tt(t, d):
    return ttnn.from_torch(t.float().contiguous(), dtype=ttnn.float32, layout=_TILE, device=d, memory_config=_DRAM)


def _stage(host, buf):
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(host.float().contiguous(), dtype=ttnn.float32, layout=_TILE), buf)


def main():
    model = R.load_reference_model()
    processor = R.build_processor()
    tok = processor.tokenizer
    inputs = dict(R.make_inputs(processor, "Speaker 0: Hello there, this is a test.", R.default_voice_sample()))
    inputs["noises"] = R.make_noises(N + 2, int(model.config.acoustic_vae_dim))
    audio_sec = N * CHUNK / SR

    device = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=400_000_000)
    try:
        pipe = P.VibeVoiceTTS(device, model, N=N, S=S)
        H, AV = pipe.hidden, pipe.acoustic_vae
        pipe._dpm_schedule(S)

        # ---- eager timing (prefill + N-frame loop), best of 3 after warm-up ----
        pipe.run(inputs, tok, collect=False)  # warm-up (compile)
        eager_t = []
        for _ in range(3):
            t0 = time.perf_counter()
            pipe.run(inputs, tok, collect=False)
            ttnn.synchronize_device(device)
            eager_t.append(time.perf_counter() - t0)
        t_eager = min(eager_t)

        # ============ traced setup ============
        lm = model.model.language_model
        layers = list(lm.layers)
        NL, hd = len(layers), layers[0].self_attn.head_dim
        kv = layers[0].self_attn.k_proj.weight.shape[0] // hd
        inv_freq = lm.rotary_emb.inv_freq.detach().float()
        ascale = float(getattr(lm.rotary_emb, "attention_scaling", 1.0))
        eps = float(lm.norm.variance_epsilon)
        fwds = [build_layer(device, ly) for ly in layers]
        fnw = _tt(lm.norm.weight.detach().reshape(1, 1, -1), device)
        valid = [tok.speech_start_id, tok.speech_end_id, tok.speech_diffusion_id, tok.eos_token_id]
        Wvalid = _tt(pipe._embw_host[valid].t(), device)

        embeds = pipe._prefill_embeds(inputs)
        Lp = int(embeds.shape[1])
        C = ((Lp + N + 8 + 31) // 32) * 32
        kvb = [(_tt(torch.zeros(1, kv, C, hd), device), _tt(torch.zeros(1, kv, C, hd), device)) for _ in range(NL)]

        emb_b = _tt(torch.zeros(1, 1, H), device)
        cos_b, sin_b = _tt(torch.zeros(1, 1, 1, hd), device), _tt(torch.zeros(1, 1, 1, hd), device)
        mask_b = _tt(torch.zeros(1, 1, 1, C), device)
        ohkv_b = _tt(torch.zeros(1, 1, C, 1), device)
        noise_b = _tt(torch.zeros(1, AV), device)
        hid_b = _tt(torch.zeros(1, 1, H), device)
        log_b = _tt(torch.zeros(1, 4), device)
        fb_b = _tt(torch.zeros(1, 1, H), device)
        wave_b = _tt(torch.zeros(1, 1, N, CHUNK), device)
        waveoh_b = _tt(torch.zeros(1, 1, N, 1), device)

        def rope(p0, T):
            pos = torch.arange(p0, p0 + T, dtype=torch.float32).unsqueeze(0)
            ang = torch.cat([torch.einsum("bt,d->btd", pos, inv_freq)] * 2, dim=-1)
            return (ang.cos() * ascale).reshape(1, 1, T, hd), (ang.sin() * ascale).reshape(1, 1, T, hd)

        def dmask(p):
            m = torch.zeros(C)
            m[p + 1 :] = -1e9
            return m.reshape(1, 1, 1, C)

        def oh(idx, n):
            o = torch.zeros(1, 1, n, 1)
            o[0, 0, idx, 0] = 1.0
            return o

        def prefill():
            cos, sin = rope(0, Lp)
            ct, st = _tt(cos, device), _tt(sin, device)
            mt = _tt(torch.triu(torch.full((Lp, Lp), -1e9), diagonal=1).reshape(1, 1, Lp, Lp), device)
            h = embeds
            for i, f in enumerate(fwds):
                h = f(h, position_embeddings=(ct, st), attention_mask=mt, kv_buf=kvb[i], cache_pos=0)
            hn = ttnn.rms_norm(h, epsilon=eps, weight=fnw, memory_config=_DRAM)
            last = ttnn.reshape(ttnn.slice(hn, [0, Lp - 1, 0], [1, Lp, H]), [1, 1, H])
            ttnn.copy(last, hid_b)
            ttnn.copy(ttnn.matmul(ttnn.reshape(last, [1, H]), Wvalid), log_b)

        def post_step():
            cond = ttnn.reshape(hid_b, [1, H])
            latent = pipe._sample_latent(cond, noise_b)
            scaled = ttnn.reshape(ttnn.subtract(ttnn.multiply(latent, 1.0 / pipe.scaling), pipe.bias), [1, AV, 1])
            audio = pipe.decoder(scaled)
            _n, semantic = pipe.semantic_model(audio)
            a_emb = pipe.acoustic_conn(ttnn.reshape(latent, [1, 1, AV]))
            s_emb = pipe.semantic_conn(semantic)
            ttnn.copy(ttnn.add(a_emb, s_emb), fb_b)
            au4 = ttnn.reshape(audio, [1, 1, 1, CHUNK])
            inv = ttnn.add(ttnn.multiply(waveoh_b, -1.0), 1.0)
            ttnn.copy(ttnn.add(ttnn.multiply(wave_b, inv), ttnn.multiply(au4, waveoh_b)), wave_b)

        def lm_step():
            h = emb_b
            for i, f in enumerate(fwds):
                h = f(h, position_embeddings=(cos_b, sin_b), attention_mask=mask_b, kv_buf=kvb[i], write_onehot=ohkv_b)
            hn = ttnn.rms_norm(h, epsilon=eps, weight=fnw, memory_config=_DRAM)
            ttnn.copy(hn, hid_b)
            ttnn.copy(ttnn.matmul(ttnn.reshape(hn, [1, H]), Wvalid), log_b)

        def stage_frame(f):
            p = Lp + f
            cos, sin = rope(p, 1)
            _stage(inputs["noises"][f], noise_b)
            _stage(cos, cos_b)
            _stage(sin, sin_b)
            _stage(dmask(p), mask_b)
            _stage(oh(p, C), ohkv_b)
            _stage(oh(f, N), waveoh_b)

        # warm-up + capture (one-time)
        cap0 = time.perf_counter()
        prefill()
        stage_frame(0)
        post_step()
        ttnn.copy(fb_b, emb_b)
        lm_step()
        ttnn.synchronize_device(device)
        prefill()
        tid_post = ttnn.begin_trace_capture(device, cq_id=0)
        post_step()
        ttnn.copy(fb_b, emb_b)
        ttnn.end_trace_capture(device, tid_post, cq_id=0)
        tid_lm = ttnn.begin_trace_capture(device, cq_id=0)
        lm_step()
        ttnn.end_trace_capture(device, tid_lm, cq_id=0)
        ttnn.synchronize_device(device)
        t_capture = time.perf_counter() - cap0

        def traced_generate():
            prefill()  # reset state (part of generation)
            for f in range(N):
                stage_frame(f)
                ttnn.execute_trace(device, tid_post, cq_id=0, blocking=False)
                ttnn.execute_trace(device, tid_lm, cq_id=0, blocking=False)
            ttnn.synchronize_device(device)

        traced_generate()  # warm
        traced_t = []
        for _ in range(3):
            t0 = time.perf_counter()
            traced_generate()
            traced_t.append(time.perf_counter() - t0)
        t_traced = min(traced_t)
        ttnn.release_trace(device, tid_post)
        ttnn.release_trace(device, tid_lm)

        print(
            "========================= RTF (N=%d frames, S=%d, %.2fs audio) ========================="
            % (N, S, audio_sec),
            flush=True,
        )
        print(
            f"eager   : {t_eager*1e3:8.1f} ms total  | {t_eager/N*1e3:6.1f} ms/frame | RTF {t_eager/audio_sec:6.3f}",
            flush=True,
        )
        print(
            f"traced  : {t_traced*1e3:8.1f} ms total  | {t_traced/N*1e3:6.1f} ms/frame | RTF {t_traced/audio_sec:6.3f}",
            flush=True,
        )
        print(
            f"speedup : {t_eager/t_traced:5.2f}x   (one-time trace capture {t_capture*1e3:.0f} ms, amortized)",
            flush=True,
        )
    finally:
        ttnn.close_device(device)


if __name__ == "__main__":
    main()
