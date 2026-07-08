"""Phase 4+5 validation: the FULL per-frame generation loop as two replayed traces with ZERO
device allocation in the steady state, producing a waveform PCC-equal to the eager pipeline.

Per frame (all-diffusion fast path):
  execute(trace_post): cond(=last LM hidden) + noise -> [S-step diffusion] -> latent -> vocode ->
                       semantic -> connectors -> feedback ; AND masked-add the audio chunk into a
                       fixed [1,1,N,3200] waveform buffer at the staged frame one-hot (Phase 4).
  host: read the 4 valid-token logits (tiny) -> constrained argmax -> record token.
  execute(trace_lm): feedback -> 28-layer decode (write_onehot KV) -> next hidden + logits.

Setup (eager, allocations fine): prefill the KV-cache, warm up (compile) the two step graphs, then
re-prefill to reset state. Capture both traces. Replay N frames staging only the changing inputs
(noise, RoPE cos/sin, decode mask, KV one-hot, waveform one-hot) via host->device copies.

Gate: PCC(waveform_traced, waveform_eager) >= 0.99  AND (if golden) >= 0.95 vs HF.
"""
import sys

import torch

sys.path.insert(0, "/local/ttuser/teja/tt-metal")
import ttnn
from models.demos.vibevoice_1_5b._stubs.qwen2_decoder_layer import build as build_layer
from models.demos.vibevoice_1_5b.tt import pipeline as P
from models.demos.vibevoice_1_5b.tt._golden import reference as R

_TILE = ttnn.TILE_LAYOUT
_DRAM = ttnn.DRAM_MEMORY_CONFIG
N, S = 6, 5


def _pcc(a, b):
    a, b = a.flatten().float(), b.flatten().float()
    n = min(a.shape[0], b.shape[0])
    return float(torch.corrcoef(torch.stack([a[:n], b[:n]]))[0, 1])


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
    golden = R.hf_reference_tts(model, processor, inputs, N=N, S=S, noises=inputs["noises"])

    device = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=300_000_000)
    try:
        pipe = P.VibeVoiceTTS(device, model, N=N, S=S)
        H, AV = pipe.hidden, pipe.acoustic_vae
        pipe._dpm_schedule(S)

        # ---- eager reference (committed path) ----
        res_e = pipe.run(inputs, tok, collect=False)
        wav_eager = P._th(res_e["waveform_tt"]).reshape(-1)
        print(f"eager tokens={res_e['tokens']}  wav={wav_eager.shape[0]}", flush=True)

        # ============ traced path ============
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
        diff_id = tok.speech_diffusion_id
        Wvalid = _tt(pipe._embw_host[valid].t(), device)  # [H,4]

        embeds = pipe._prefill_embeds(inputs)  # [1,L,H]
        Lp = int(embeds.shape[1])
        C = ((Lp + N + 8 + 31) // 32) * 32
        kvb = [(_tt(torch.zeros(1, kv, C, hd), device), _tt(torch.zeros(1, kv, C, hd), device)) for _ in range(NL)]
        noises_tt = [_tt(n, device) for n in inputs["noises"]]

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

        # resident buffers
        emb_b = _tt(torch.zeros(1, 1, H), device)  # = feedback fed to next decode
        cos_b, sin_b = _tt(torch.zeros(1, 1, 1, hd), device), _tt(torch.zeros(1, 1, 1, hd), device)
        mask_b = _tt(torch.zeros(1, 1, 1, C), device)
        ohkv_b = _tt(torch.zeros(1, 1, C, 1), device)
        noise_b = _tt(torch.zeros(1, AV), device)
        hid_b = _tt(torch.zeros(1, 1, H), device)  # LM output hidden (= next cond)
        log_b = _tt(torch.zeros(1, 4), device)
        fb_b = _tt(torch.zeros(1, 1, H), device)
        wave_b = _tt(torch.zeros(1, 1, N, 3200), device)
        waveoh_b = _tt(torch.zeros(1, 1, N, 1), device)

        def prefill():
            cos, sin = rope(0, Lp)
            ct, st = _tt(cos, device), _tt(sin, device)
            mt = _tt(torch.triu(torch.full((Lp, Lp), -1e9), diagonal=1).reshape(1, 1, Lp, Lp), device)
            h = embeds
            for i, f in enumerate(fwds):
                h = f(h, position_embeddings=(ct, st), attention_mask=mt, kv_buf=kvb[i], cache_pos=0)
            hn = ttnn.rms_norm(h, epsilon=eps, weight=fnw, memory_config=_DRAM)  # [1,Lp,H]
            last = ttnn.reshape(ttnn.slice(hn, [0, Lp - 1, 0], [1, Lp, H]), [1, 1, H])
            ttnn.copy(last, hid_b)
            ttnn.copy(ttnn.matmul(ttnn.reshape(last, [1, H]), Wvalid), log_b)

        def post_step():
            cond = ttnn.reshape(hid_b, [1, H])
            latent = pipe._sample_latent(cond, noise_b)  # [1,AV]
            scaled = ttnn.reshape(ttnn.subtract(ttnn.multiply(latent, 1.0 / pipe.scaling), pipe.bias), [1, AV, 1])
            audio = pipe.decoder(scaled)  # [1,1,3200]
            _n, semantic = pipe.semantic_model(audio)
            a_emb = pipe.acoustic_conn(ttnn.reshape(latent, [1, 1, AV]))
            s_emb = pipe.semantic_conn(semantic)
            ttnn.copy(ttnn.add(a_emb, s_emb), fb_b)
            # Phase 4: masked-add the audio chunk into the fixed waveform buffer at the frame one-hot
            au4 = ttnn.reshape(audio, [1, 1, 1, 3200])
            inv = ttnn.add(ttnn.multiply(waveoh_b, -1.0), 1.0)
            ttnn.copy(ttnn.add(ttnn.multiply(wave_b, inv), ttnn.multiply(au4, waveoh_b)), wave_b)

        def lm_step():
            h = emb_b
            for i, f in enumerate(fwds):
                h = f(h, position_embeddings=(cos_b, sin_b), attention_mask=mask_b, kv_buf=kvb[i], write_onehot=ohkv_b)
            hn = ttnn.rms_norm(h, epsilon=eps, weight=fnw, memory_config=_DRAM)  # [1,1,H]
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

        # prefill (compile + state), warmup post+lm (compile), then re-prefill to reset state
        prefill()
        stage_frame(0)
        # feed prefill hidden's would-be feedback: warmup just needs compile, so run post then lm
        post_step()
        ttnn.copy(fb_b, emb_b)
        lm_step()
        ttnn.synchronize_device(device)
        prefill()  # reset hid_b/log_b + kv prefill region (kv[Lp] stays dirty; frame0 overwrites it)

        tid_post = ttnn.begin_trace_capture(device, cq_id=0)
        post_step()
        ttnn.copy(fb_b, emb_b)  # feedback -> next decode input (captured)
        ttnn.end_trace_capture(device, tid_post, cq_id=0)
        tid_lm = ttnn.begin_trace_capture(device, cq_id=0)
        lm_step()
        ttnn.end_trace_capture(device, tid_lm, cq_id=0)

        tokens = []
        for f in range(N):
            sel = int(P._th(ttnn.argmax(log_b, dim=-1)).reshape(-1)[0])
            ntok = int(valid[sel])
            tokens.append(ntok)
            if ntok != diff_id:
                print(f"  frame {f}: non-diffusion token {ntok} (traced fast path handles diffusion only)", flush=True)
                break
            stage_frame(f)
            ttnn.execute_trace(device, tid_post, cq_id=0, blocking=True)  # writes fb_b->emb_b, waveform[f]
            ttnn.execute_trace(device, tid_lm, cq_id=0, blocking=True)  # emb_b(=fb) -> hid_b, log_b, kv
        ttnn.release_trace(device, tid_post)
        ttnn.release_trace(device, tid_lm)

        wav_traced = P._th(ttnn.reshape(wave_b, [1, 1, N * 3200])).reshape(-1)
        wav_hf = golden["waveform"].reshape(-1)
        pcc_e = _pcc(wav_traced, wav_eager)
        pcc_hf = _pcc(wav_traced, wav_hf)
        print(f"traced tokens={tokens}", flush=True)
        print(f"PCC(traced,eager)={pcc_e:.6f}  PCC(traced,HF)={pcc_hf:.6f}", flush=True)
        ok = pcc_e >= 0.99 and pcc_hf >= 0.95
        print(f"PHASE45_TRACE_E2E {'PASS' if ok else 'FAIL'}", flush=True)
    finally:
        ttnn.close_device(device)


if __name__ == "__main__":
    main()
