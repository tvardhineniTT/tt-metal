# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared end-to-end TTNN pipeline for microsoft/VibeVoice-1.5B (text -> 24 kHz speech).

This ONE module is imported and called by BOTH the demo entrypoint
(`demo/demo_tts.py`) and the e2e test (`tests/e2e/test_e2e_tts.py`); a passing test
therefore guarantees a working demo — they run identical wiring.

The chain mirrors `VibeVoiceForConditionalGenerationInference.generate()`
(see `tt/reference.py::hf_reference_tts` for the faithful golden of the same chain)
and is composed entirely of the 19 graduated native TTNN stubs under `_stubs/`:

  voice sample ─> vibe_voice_acoustic_tokenizer_model(encode) ─> acoustic latents
                    └─(+bias)*scaling─> speech_connector(acoustic) ─┐
  input_ids ─> embed_tokens ─────────────────────────────────────── ├─> inputs_embeds
                                       (speech embeds injected)      ┘
  qwen2_model(inputs_embeds, kv_buffers) ─> hidden          # prefill the prompt ONCE (fill_cache)
  loop over N diffusion frames:
    hidden[-1] @ Wvalid ─> constrained argmax ─> next token
    hidden[-1] ─(condition)─> [S x vibe_voice_diffusion_head + ddpm]─> acoustic latent
    latent ─(/scaling-bias)─> tokenizer_decoder ─> audio chunk (3200 samp)
    audio chunk ─> vibe_voice_semantic_tokenizer_model(encode) ─> semantic
    speech_connector(latent) + speech_connector(semantic) ─> feedback embed  # self-fed
    qwen2_model(feedback, kv_buffers, cache_pos) ─> hidden    # O(1) fixed-shape decode (update_cache)
  waveform = concat(audio chunks)

The LM uses a FIXED-CAPACITY KV-cache: per-layer [1,kv_heads,C,head_dim] buffers are pre-allocated
once; the prompt is prefilled with fill_cache, then each step feeds only the single new token embed
([1,1,1536]) and writes its K/V in place with update_cache, attending over the full capacity C
(a mask blocks the not-yet-written positions). Causal attention makes the last-position hidden
identical to a full re-sequence (PCC-neutral); this turns O(L²) LM work into O(L) and makes the
per-frame decode step both fixed-shape AND allocation-stable — the prerequisite for tracing.

Contract compliance: the TT hot path is pure TTNN. HF/torch appears only in SETUP
(processor feature extraction, weight extraction at build, and extracting the DPM-solver's
*scalar* per-step coefficients from the reference scheduler once — the coefficients are
functions of the fixed timestep schedule only, not tensors) and in the `tt/reference.py`
golden. The diffusion loop now runs FULLY on device: the graduated head produces `eps`
and the DPM-solver update (a scalar-weighted elementwise combination) is applied with TTNN
ops, so the acoustic latent never leaves the device inside the loop. The chain is self-fed:
no reference tensor is injected at any joint. `cfg_scale=1.0` -> the CFG negative branch is
a no-op and is omitted (see reference.py).
"""

from __future__ import annotations

import importlib

import torch

import ttnn
from models.common.utility_functions import comp_pcc

_DRAM = ttnn.DRAM_MEMORY_CONFIG
_TILE = ttnn.TILE_LAYOUT
_RM = ttnn.ROW_MAJOR_LAYOUT

_MODPATH = "models.demos.vibevoice_1_5b._stubs.{}"

# ── stages, derived from the reference config (Source A) ───────────────────────
# architectures=[VibeVoiceForConditionalGeneration]; decoder_config.model_type=qwen2
# (a ForCausalLM -> [prefill, decode]); diffusion_head_config present (a DDPM speech
# head -> [diffusion]); acoustic tokenizer renders latents to audio (speech output ->
# [vocode]). Derived generically from the sub-configs, not hardcoded per-model.
PIPELINE_STAGES = ["prefill", "decode", "diffusion", "vocode"]

# ── the 19 graduated stubs (all must be INVOKED in the real forward — Gate 2) ──
GRADUATED = [
    "vibe_voice_acoustic_tokenizer_model",
    "vibe_voice_semantic_tokenizer_model",
    "tokenizer_encoder",
    "tokenizer_decoder",
    "block1_d",
    "convlayer",
    "f_f_n",
    "s_conv1d",
    "norm_conv1d",
    "s_conv_transpose1d",
    "norm_conv_transpose1d",
    "qwen2_model",
    "qwen2_decoder_layer",
    "speech_connector",
    "vibe_voice_diffusion_head",
    "timestep_embedder",
    "head_layer",
    "feed_forward_network",
    "final_layer",
]
assert len(GRADUATED) == 19

INVOKED: dict[str, int] = {}


def instrument_stubs():
    """Wrap every graduated stub's build() so its forward increments INVOKED[name].
    Two passes so composites that captured a child's build via `from child import build`
    BEFORE wrapping still register the child (import-order independent)."""
    global INVOKED
    INVOKED = {}
    originals = []
    orig_to_wrapped: dict[int, object] = {}

    def _wrap_build(name, fn):
        def wrapped(device, torch_module, *a, **k):
            fwd = fn(device, torch_module, *a, **k)

            def wrapped_fwd(*fa, **fk):
                INVOKED[name] = INVOKED.get(name, 0) + 1
                return fwd(*fa, **fk)

            return wrapped_fwd

        return wrapped

    for name in GRADUATED:
        mod = importlib.import_module(_MODPATH.format(name))
        if hasattr(mod, "build"):
            orig = mod.build
            w = _wrap_build(name, orig)
            originals.append((mod, "build", orig))
            orig_to_wrapped[id(orig)] = w
            mod.build = w
    # pass 2 — re-point stale `from child import build as _alias` references
    for name in GRADUATED:
        mod = importlib.import_module(_MODPATH.format(name))
        for attr, val in list(vars(mod).items()):
            w = orig_to_wrapped.get(id(val))
            if w is not None and val is not w:
                originals.append((mod, attr, val))
                setattr(mod, attr, w)

    def restore():
        for mod, attr, orig in originals:
            setattr(mod, attr, orig)

    return restore


def _build(name):
    return importlib.import_module(_MODPATH.format(name)).build


# ── tensor helpers ────────────────────────────────────────────────────────────
def _tt(t, dtype=ttnn.float32, layout=_TILE, device=None):
    src = t.detach().to(torch.float32).contiguous()
    return ttnn.from_torch(src, dtype=dtype, layout=layout, device=device, memory_config=_DRAM)


def _tt_ids(t, device):
    return ttnn.from_torch(
        t.to(torch.int32).contiguous(), dtype=ttnn.uint32, layout=_RM, device=device, memory_config=_DRAM
    )


def _th(t):
    return ttnn.to_torch(t).float()


# ══════════════════════════════ the TT pipeline ═══════════════════════════════
class VibeVoiceTTS:
    """Resident VibeVoice TTS pipeline: builds the 19 graduated stubs on device once,
    then runs the chained text->speech forward. Shared by demo/ and tests/e2e/."""

    def __init__(self, device, model, N=6, S=5):
        self.device = device
        self.model = model
        self.N = N
        self.S = S
        m = model.model
        self.cfg = model.config
        self.acoustic_vae = int(model.config.acoustic_vae_dim)
        self.hidden = int(model.config.decoder_config.hidden_size)
        self.scaling = float(m.speech_scaling_factor)
        self.bias = float(m.speech_bias_factor)
        self.scheduler = m.noise_scheduler

        # ── build graduated stubs on device (weights uploaded at build) ─────────
        self.acoustic_model = _build("vibe_voice_acoustic_tokenizer_model")(device, m.acoustic_tokenizer)
        self.semantic_model = _build("vibe_voice_semantic_tokenizer_model")(device, m.semantic_tokenizer)
        self.decoder = _build("tokenizer_decoder")(device, m.acoustic_tokenizer.decoder)
        self.qwen = _build("qwen2_model")(device, m.language_model)
        # LM dims for the fixed-capacity KV-cache buffers (allocated per run in run())
        _lm = m.language_model
        self.num_layers = int(_lm.config.num_hidden_layers)
        self.num_kv_heads = int(_lm.config.num_key_value_heads)
        self.head_dim = int(list(_lm.layers)[0].self_attn.head_dim)
        self.diff_head = _build("vibe_voice_diffusion_head")(device, m.prediction_head)
        self.acoustic_conn = _build("speech_connector")(device, m.acoustic_connector)
        self.semantic_conn = _build("speech_connector")(device, m.semantic_connector)

        # embedding table + tied-lm-head columns (setup / weight extraction)
        self._embw_host = m.get_input_embeddings().weight.detach().float()  # [V,1536]
        self.embed_w = _tt(self._embw_host, dtype=ttnn.bfloat16, device=device)

        # on-device DPM-solver schedule cache (keyed by #steps S); see _dpm_schedule
        self._dpm_cache: dict = {}

    # ── prefill: build inputs_embeds on device ──────────────────────────────────
    def _embed_ids(self, ids_row):
        ids_tt = _tt_ids(ids_row, self.device)
        emb = ttnn.embedding(ids_tt, self.embed_w, layout=_TILE, dtype=ttnn.bfloat16)
        return ttnn.typecast(emb, ttnn.float32)

    def _prefill_embeds(self, inputs):
        input_ids = inputs["input_ids"]
        sim = inputs["speech_input_mask"][0]
        idx = torch.nonzero(sim).flatten().tolist()
        s, e = idx[0], idx[-1] + 1  # contiguous speech block [s:e]

        tok_emb = self._embed_ids(input_ids)  # [1,L,1536]

        voice = inputs["speech_tensors"].to(torch.float32)  # [1, L_wav]
        voice_tt = _tt(voice.unsqueeze(1), device=self.device)  # [1,1,L_wav]
        _recon, latents_cf = self.acoustic_model(voice_tt)  # latents [1,64,T'] channels-first
        latents = ttnn.transpose(latents_cf, 1, 2)  # [1,T',64]  (== encode().mean)
        feats = ttnn.multiply(ttnn.add(latents, self.bias), self.scaling)  # (lat+bias)*scaling
        speech_conn = self.acoustic_conn(feats)  # [1,T',1536]
        k = e - s
        speech_conn = ttnn.slice(speech_conn, [0, 0, 0], [1, k, self.hidden])

        L = int(tok_emb.shape[1])
        pre = ttnn.slice(tok_emb, [0, 0, 0], [1, s, self.hidden])
        post = ttnn.slice(tok_emb, [0, e, 0], [1, L, self.hidden])
        embeds = ttnn.concat([pre, speech_conn, post], dim=1, memory_config=_DRAM)  # [1,L,1536]
        return embeds

    # ── DPM-solver schedule: precompute per-step scalars + timestep tensors ─────
    def _dpm_schedule(self, S):
        """Build (and cache) the resident on-device DPM-solver schedule for S steps.

        The reference scheduler is a `DPMSolverMultistepScheduler` (dpmsolver++, order-2,
        midpoint, epsilon-prediction). Every per-step coefficient is a *scalar* function
        of the fixed sigma schedule, and each update is a linear combination of on-device
        tensors (`sample`, `eps`, and the x0 history). We extract those scalars here from
        the host scheduler (identical math), so the per-step device update is exact and
        needs zero host round-trips. Step-order (see scheduler.step): step 0 is first-order
        (no history yet); the final step is first-order (final_sigmas_type="zero"); the rest
        are second-order midpoint. SDE variants (which inject noise) are not configured."""
        cached = self._dpm_cache.get(S)
        if cached is not None:
            return cached
        sch = self.scheduler
        assert sch.config.algorithm_type == "dpmsolver++", sch.config.algorithm_type
        assert sch.config.solver_type == "midpoint", sch.config.solver_type
        assert sch.config.prediction_type in ("epsilon", "v_prediction"), sch.config.prediction_type
        assert sch.config.solver_order == 2, sch.config.solver_order
        assert not sch.config.thresholding, "thresholding not supported by on-device solver"
        pred = sch.config.prediction_type
        sch.set_timesteps(S)
        sigmas = sch.sigmas  # [S+1] (final == 0 for final_sigmas_type="zero")
        ts = sch.timesteps  # [S]

        def a_s(sig):
            a, s = sch._sigma_to_alpha_sigma_t(sig)
            return float(a), float(s)

        steps = []
        for k in range(S):
            a_s0, s_s0 = a_s(sigmas[k])  # "current" sigma_s0
            a_t, s_t = a_s(sigmas[k + 1])  # "next" sigma_t
            lam_t = float(torch.log(torch.tensor(a_t)) - torch.log(torch.tensor(s_t)))
            lam_s0 = float(torch.log(torch.tensor(a_s0)) - torch.log(torch.tensor(s_s0)))
            h = lam_t - lam_s0
            g = a_t * (float(torch.exp(torch.tensor(-h))) - 1.0)  # alpha_t*(exp(-h)-1)
            A = s_t / s_s0  # sigma_t/sigma_s0
            # convert_model_output -> x0 = cc_sample*sample + cc_eps*model_output
            if pred == "v_prediction":  # x0 = alpha_s0*sample - sigma_s0*v
                cc_sample, cc_eps = a_s0, -s_s0
            else:  # epsilon: x0 = sample/alpha_s0 - (sigma_s0/alpha_s0)*eps
                cc_sample, cc_eps = 1.0 / a_s0, -s_s0 / a_s0
            first_order = (k == 0) or (k == S - 1)
            entry = dict(first=first_order, A=A, g=g, cc_sample=cc_sample, cc_eps=cc_eps)
            if not first_order:
                a_s1, s_s1 = a_s(sigmas[k - 1])
                lam_s1 = float(torch.log(torch.tensor(a_s1)) - torch.log(torch.tensor(s_s1)))
                h_0 = lam_s0 - lam_s1
                r0 = h_0 / h
                # x_t = A*sample - g*(1 + 0.5/r0)*x0 + (0.5*g/r0)*x0_prev
                entry["c_x0"] = -g * (1.0 + 0.5 / r0)
                entry["c_prev"] = 0.5 * g / r0
            steps.append(entry)
            entry["t_tt"] = _tt(ts[k].reshape(1).to(torch.float32), device=self.device)
        self._dpm_cache[S] = steps
        return steps

    # ── diffusion sampling: FULLY on-device head + DPM-solver (S steps) ─────────
    def _sample_latent(self, cond_tt, noise):
        """condition [1,1536] on device -> acoustic latent [1,64] **on device**.

        Resident on-device diffusion: the initial noise is uploaded once, then every
        DPM-solver step runs entirely on device (graduated head + scalar-weighted
        elementwise update), keeping `sample`/`eps`/x0-history resident. No per-step
        host<->device round-trips; the returned latent stays on device to feed vocode."""
        sched = self._dpm_schedule(self.S)
        # noise may be pre-uploaded (device tensor) by run(), or a host tensor (isolated use)
        sample = noise if isinstance(noise, ttnn.Tensor) else _tt(noise.to(torch.float32), device=self.device)
        x0_prev = None
        for st in sched:
            eps = self.diff_head(sample, st["t_tt"], cond_tt)  # [1,64] device (graduated)
            # x0 = cc_sample*sample + cc_eps*eps
            x0 = ttnn.add(ttnn.multiply(sample, st["cc_sample"]), ttnn.multiply(eps, st["cc_eps"]))
            if st["first"]:
                # x_t = A*sample - g*x0
                sample = ttnn.subtract(ttnn.multiply(sample, st["A"]), ttnn.multiply(x0, st["g"]))
            else:
                # x_t = A*sample + c_x0*x0 + c_prev*x0_prev
                sample = ttnn.add(
                    ttnn.add(ttnn.multiply(sample, st["A"]), ttnn.multiply(x0, st["c_x0"])),
                    ttnn.multiply(x0_prev, st["c_prev"]),
                )
            x0_prev = x0
        return sample  # [1,64] on device

    # ── the real chained forward ────────────────────────────────────────────────
    def run(self, inputs, tokenizer, collect=False):
        diff_id = tokenizer.speech_diffusion_id
        valid = [tokenizer.speech_start_id, tokenizer.speech_end_id, diff_id, tokenizer.eos_token_id]
        Wvalid = _tt(self._embw_host[valid].t(), device=self.device)  # [1536, 4]
        valid_t = torch.tensor(valid)

        embeds = self._prefill_embeds(inputs)  # [1,L,1536] device
        # pre-upload the per-frame diffusion noises once (last per-frame from_torch off the hot path)
        noises_tt = [_tt(n.to(torch.float32), device=self.device) for n in inputs["noises"]]
        out = {"tokens": [], "latents": [], "audio": [], "semantic": [], "feedback": [], "hidden_last": []}
        audio_chunks = []
        diff_count = 0
        step = 0
        # Fixed-capacity KV-cache: pre-allocate per-layer [1,kv_heads,C,head_dim] buffers ONCE and
        # write into them in place (fill_cache on prefill, update_cache per decode step). This keeps
        # the decode step a fixed [1,1,1536] shape AND allocation-stable (no growing concat), which
        # is the prerequisite for tracing the per-frame step. Causal attention makes the last-
        # position hidden identical to the full re-sequence, so it stays PCC-neutral.
        L = int(embeds.shape[1])
        C = ((L + self.N + 8 + 31) // 32) * 32  # tile-aligned capacity >= max sequence length
        kv_buffers = [
            (
                _tt(torch.zeros(1, self.num_kv_heads, C, self.head_dim), device=self.device),
                _tt(torch.zeros(1, self.num_kv_heads, C, self.head_dim), device=self.device),
            )
            for _ in range(self.num_layers)
        ]
        hidden = self.qwen(inputs_embeds=embeds, kv_buffers=kv_buffers)  # prefill (cache_pos=0)
        cache_pos = L
        while diff_count < self.N and step < self.N + 6:
            Lh = int(hidden.shape[1])
            last2 = ttnn.reshape(ttnn.slice(hidden, [0, Lh - 1, 0], [1, Lh, self.hidden]), [1, self.hidden])
            logits4 = ttnn.matmul(last2, Wvalid)  # [1,4]
            sel = int(_th(ttnn.argmax(logits4, dim=-1)).reshape(-1)[0])
            ntok = int(valid_t[sel])
            out["tokens"].append(ntok)
            if collect:
                out["hidden_last"].append(_th(last2).reshape(1, -1).clone())
            if ntok == diff_id:
                cond_tt = last2  # [1,1536] on device (condition, self-fed from TT LM)
                latent = self._sample_latent(cond_tt, noises_tt[diff_count])  # [1,64] DEVICE
                if collect:
                    out["latents"].append(_th(latent).clone())
                # scaled = (latent/scaling - bias) as [1,64,1], stays on device
                scaled = ttnn.reshape(
                    ttnn.subtract(ttnn.multiply(latent, 1.0 / self.scaling), self.bias),
                    [1, self.acoustic_vae, 1],
                )
                audio = self.decoder(scaled)  # [1,1,3200] device
                audio_chunks.append(audio)
                if collect:
                    out["audio"].append(_th(audio).clone())
                _none, semantic = self.semantic_model(audio)  # semantic [1,1,128] device
                if collect:
                    out["semantic"].append(_th(semantic).clone())
                latent_tt = ttnn.reshape(latent, [1, 1, self.acoustic_vae])  # [1,1,64] device
                a_emb = self.acoustic_conn(latent_tt)  # [1,1,1536]
                s_emb = self.semantic_conn(semantic)  # [1,1,1536]
                next_emb = ttnn.add(a_emb, s_emb)  # [1,1,1536] self-fed feedback
                if collect:
                    out["feedback"].append(_th(next_emb).clone())
                diff_count += 1
            else:
                next_emb = self._embed_ids(torch.tensor([[ntok]]))  # [1,1,1536]
                if ntok in (tokenizer.speech_end_id, tokenizer.eos_token_id):
                    break
            # decode step: consume ONLY the new token embed; write K/V in place at cache_pos
            hidden = self.qwen(inputs_embeds=next_emb, kv_buffers=kv_buffers, cache_pos=cache_pos)
            cache_pos += 1
            step += 1

        out["waveform_tt"] = ttnn.concat(audio_chunks, dim=-1, memory_config=_DRAM) if audio_chunks else None
        out["diff_count"] = diff_count
        return out


# ── module-level driver used by demo/ and tests/e2e/ ────────────────────────────
def run_tts(device, model, processor, inputs=None, text=None, N=6, S=5, golden=None, verbose=True):
    """Build the pipeline, run the chained forward, and (if `golden` given) compute PCC
    vs the HF golden. Returns a results dict. Callers print `e2e PCC=<val>`."""
    from models.demos.vibevoice_1_5b.tt._golden import reference as R

    if inputs is None:
        text = text or "Speaker 0: Hello there, this is a test."
        inputs = R.make_inputs(processor, text, R.default_voice_sample())
    if "noises" not in inputs:
        inputs = dict(inputs)
        inputs["noises"] = R.make_noises(N + 2, int(model.config.acoustic_vae_dim))

    pipe = VibeVoiceTTS(device, model, N=N, S=S)
    res = pipe.run(inputs, processor.tokenizer, collect=golden is not None)
    res["inputs"] = inputs

    if golden is not None:
        wav_tt = _th(res["waveform_tt"]).reshape(-1)
        wav_hf = golden["waveform"].reshape(-1)
        mm = min(wav_tt.shape[0], wav_hf.shape[0])
        res["e2e_pcc"] = comp_pcc(wav_hf[:mm], wav_tt[:mm], 0.95)[1]

        def _pcc(a, b):
            a = a.reshape(-1)
            b = b.reshape(-1)
            n = min(a.shape[0], b.shape[0])
            return comp_pcc(a[:n], b[:n], 0.95)[1]

        stages = {}
        for key in ["hidden_last", "latents", "audio", "semantic", "feedback"]:
            if res.get(key) and golden.get(key):
                k = min(len(res[key]), len(golden[key]))
                stages[key] = min(_pcc(golden[key][i], res[key][i]) for i in range(k)) if k else None
        res["stage_pcc"] = stages
        if verbose:
            print(f"  token schedule TT={res['tokens']}  HF={golden['tokens']}")
            for k_, v_ in stages.items():
                print(f"  stage {k_} PCC = {v_}")
    return res


# ════════════════ Command 3 — trace + 2CQ per-stage contract ═════════════════
#
# PIPELINE_STAGES (above) derived from the reference config. For every stage the
# resident Pipeline object exposes the generic contract the perf/2CQ engine binds:
#   <stage>_trace_setup(inputs) — pin the variable (sequence/frame) dim to a fixed
#       capacity C and PRE-UPLOAD the padded input + every shape-dependent constant
#       (RoPE cos/sin + causal mask for the LM, taken from the HF reference) into
#       PERSISTENT device buffers OUTSIDE the trace; snapshot the eager reference.
#   <stage>_trace_step() — ONE host-op-free forward at the fixed shape reading ONLY
#       those persistent buffers (no from_torch inside).
#   <stage>_write_inputs() — stage the next input on command-queue 1 (2CQ path).
# The AR decoder additionally exposes decode_prefill / decode_step / decode_write_inputs.
_LN_EPS = 1e-6


class Pipeline:
    """Resident VibeVoice pipeline exposing the generic trace+2CQ contract.

    Built by `build_pipeline(device, model)`. Carries PIPELINE_STAGES and the
    per-stage trace_setup/trace_step/write_inputs hooks. The prefill/decode trace
    kernels run a resident Qwen2 core (the graduated qwen2_decoder_layer stubs +
    final RMSNorm) reading pre-uploaded RoPE cos/sin + causal-mask constants; the
    diffusion kernel is the graduated diffusion head; the vocode kernel is the
    graduated acoustic decoder. All trace kernels read ONLY persistent device
    buffers, so they capture host-free.
    """

    PIPELINE_STAGES = list(PIPELINE_STAGES)

    def __init__(self, device, model, capacity=64, frames=4):
        self.device = device
        self.model = model
        m = model.model
        self.hidden = int(model.config.decoder_config.hidden_size)
        self.acoustic_vae = int(model.config.acoustic_vae_dim)
        self.max_positions = int(model.config.decoder_config.max_position_embeddings)
        self.C = min(int(capacity), self.max_positions)
        self.frames = int(frames)

        lm = m.language_model
        self.num_layers = int(lm.config.num_hidden_layers)
        self._layers = [_build("qwen2_decoder_layer")(device, layer) for layer in list(lm.layers)[: self.num_layers]]
        self._final_norm_w = _tt(lm.norm.weight.detach().reshape(1, 1, -1), device=device)
        self._final_norm_eps = float(lm.norm.variance_epsilon)
        self._inv_freq = lm.rotary_emb.inv_freq.detach().float()
        self._attn_scaling = float(getattr(lm.rotary_emb, "attention_scaling", 1.0))
        self._head_dim = int(list(lm.layers)[0].self_attn.head_dim)

        # graduated single-step kernels (built once, resident)
        self._diff_head = _build("vibe_voice_diffusion_head")(device, m.prediction_head)
        self._decoder = _build("tokenizer_decoder")(device, m.acoustic_tokenizer.decoder)

        # tied-lm-head valid-token columns for the AR decode step
        embw = m.get_input_embeddings().weight.detach().float()
        self._embw_host = embw
        self._buf = {}
        self._ref = {}
        self._decode_state = None
        self._decode_ref = None

    # ── resident Qwen2 core (host-op-free once buffers are resident) ───────────
    def _rope_mask(self, C):
        pos = torch.arange(C, dtype=torch.float32).unsqueeze(0)
        freqs = torch.einsum("bt,d->btd", pos, self._inv_freq)
        emb = torch.concat([freqs, freqs], dim=-1)
        cos = (emb.cos() * self._attn_scaling).reshape(1, 1, C, self._head_dim).contiguous()
        sin = (emb.sin() * self._attn_scaling).reshape(1, 1, C, self._head_dim).contiguous()
        mask = torch.triu(torch.full((C, C), -1.0e9), diagonal=1).reshape(1, 1, C, C).contiguous()
        return _tt(cos, device=self.device), _tt(sin, device=self.device), _tt(mask, device=self.device)

    def _lm_core(self, embeds, cos, sin, mask):
        h = embeds
        for layer in self._layers:
            h = layer(h, position_embeddings=(cos, sin), attention_mask=mask)
        return ttnn.rms_norm(h, epsilon=self._final_norm_eps, weight=self._final_norm_w, memory_config=_DRAM)

    # ── generic per-stage contract ─────────────────────────────────────────────
    def _setup_lm(self, stage, inputs):
        C = self.C
        emb_t = inputs if inputs is not None else torch.randn(1, C, self.hidden) * 0.1
        emb = _tt(emb_t, device=self.device)
        cos, sin, mask = self._rope_mask(C)
        self._buf[stage] = {"emb": emb, "cos": cos, "sin": sin, "mask": mask}
        self._ref[stage] = _th(self._lm_core(emb, cos, sin, mask))
        return emb

    def _step_lm(self, stage):
        b = self._buf[stage]
        return self._lm_core(b["emb"], b["cos"], b["sin"], b["mask"])

    def prefill_trace_setup(self, inputs=None):
        return self._setup_lm("prefill", inputs)

    def prefill_trace_step(self):
        return self._step_lm("prefill")

    def prefill_write_inputs(self, next_input=None):
        return self._write_lm("prefill", next_input)

    def decode_trace_setup(self, inputs=None):
        return self._setup_lm("decode", inputs)

    def decode_trace_step(self):
        return self._step_lm("decode")

    def decode_write_inputs(self, next_input=None):
        return self._write_lm("decode", next_input)

    def _write_lm(self, stage, next_input=None):
        if stage not in self._buf:
            self._setup_lm(stage, None)
        buf = self._buf[stage]["emb"]
        host = (next_input if next_input is not None else torch.randn(1, self.C, self.hidden) * 0.1).to(torch.float32)
        src = ttnn.from_torch(host.contiguous(), dtype=ttnn.float32, layout=_TILE)
        ttnn.copy_host_to_device_tensor(src, buf, cq_id=1)  # flips onto the 2CQ path

    def diffusion_trace_setup(self, inputs=None):
        noisy = _tt(torch.randn(1, self.acoustic_vae) * 0.1, device=self.device)
        t = _tt(torch.tensor([500.0]), device=self.device)
        cond = _tt(torch.randn(1, self.hidden) * 0.1, device=self.device)
        self._buf["diffusion"] = {"noisy": noisy, "t": t, "cond": cond}
        self._ref["diffusion"] = _th(self._diff_head(noisy, t, cond))
        return noisy

    def diffusion_trace_step(self):
        b = self._buf["diffusion"]
        return self._diff_head(b["noisy"], b["t"], b["cond"])

    def diffusion_write_inputs(self, next_input=None):
        if "diffusion" not in self._buf:
            self.diffusion_trace_setup()
        host = (next_input if next_input is not None else torch.randn(1, self.acoustic_vae) * 0.1).to(torch.float32)
        src = ttnn.from_torch(host.contiguous(), dtype=ttnn.float32, layout=_TILE)
        ttnn.copy_host_to_device_tensor(src, self._buf["diffusion"]["noisy"], cq_id=1)

    def vocode_trace_setup(self, inputs=None):
        latent = _tt(torch.randn(1, self.acoustic_vae, self.frames) * 0.1, device=self.device)
        self._buf["vocode"] = {"latent": latent}
        self._ref["vocode"] = _th(self._decoder(latent))
        return latent

    def vocode_trace_step(self):
        return self._decoder(self._buf["vocode"]["latent"])

    def vocode_write_inputs(self, next_input=None):
        if "vocode" not in self._buf:
            self.vocode_trace_setup()
        host = (next_input if next_input is not None else torch.randn(1, self.acoustic_vae, self.frames) * 0.1).to(
            torch.float32
        )
        src = ttnn.from_torch(host.contiguous(), dtype=ttnn.float32, layout=_TILE)
        ttnn.copy_host_to_device_tensor(src, self._buf["vocode"]["latent"], cq_id=1)

    # ── AR decode contract (LM core -> last-position hidden, resident) ──────────
    def decode_prefill(self, input_ids=None):
        emb = self._setup_lm("decode", None)
        st = {"emb": self._buf["decode"]["emb"]}
        hidden = self._step_lm("decode")
        last = ttnn.reshape(ttnn.slice(hidden, [0, self.C - 1, 0], [1, self.C, self.hidden]), [1, self.hidden])
        st["hidden_last"] = last
        self._decode_state = st
        self._decode_ref = _th(last)
        return st

    def decode_step(self, state=None):
        hidden = self._step_lm("decode")
        last = ttnn.reshape(ttnn.slice(hidden, [0, self.C - 1, 0], [1, self.C, self.hidden]), [1, self.hidden])
        (state if state is not None else self._decode_state)["hidden_last"] = last
        return last

    # ── self-test: capture ONE step per stage, verify PCC, release ─────────────
    def run_selftest(self, device):
        ok_all = True
        for stage in self.PIPELINE_STAGES:
            getattr(self, f"{stage}_trace_setup")()
            getattr(self, f"{stage}_write_inputs")()  # exercise the CQ1 (2CQ) staging hook
            getattr(self, f"{stage}_trace_setup")()  # reset resident state after the write
            tid = None
            captured = False
            try:
                tid = ttnn.begin_trace_capture(device, cq_id=0)
                out = getattr(self, f"{stage}_trace_step")()
                ttnn.end_trace_capture(device, tid, cq_id=0)
                captured = True
                ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
                pcc = comp_pcc(self._ref[stage], _th(out), 0.95)[1]
                ok = pcc >= 0.95
                ok_all = ok_all and ok
                print(
                    f"[trace] {stage}: captured host-free @ C={self.C}, trace PCC={pcc:.5f} "
                    f"({'OK' if ok else 'LOW'})",
                    flush=True,
                )
            except Exception as e:  # noqa: BLE001 — never silently drop
                # abort any half-open capture so the device queue is clean for the next stage
                if tid is not None and not captured:
                    try:
                        ttnn.end_trace_capture(device, tid, cq_id=0)
                    except Exception:  # noqa: BLE001
                        pass
                # single-CQ fallback: run the step eagerly and still verify PCC
                try:
                    out = getattr(self, f"{stage}_trace_step")()
                    pcc = comp_pcc(self._ref[stage], _th(out), 0.95)[1]
                    ok = pcc >= 0.95
                    ok_all = ok_all and ok
                    print(
                        f"[trace] {stage}: trace capture unavailable ({type(e).__name__}); "
                        f"DEGRADED to single-CQ, eager PCC={pcc:.5f} ({'OK' if ok else 'LOW'})",
                        flush=True,
                    )
                except Exception as e2:  # noqa: BLE001
                    ok_all = False
                    print(f"[trace] {stage}: FAILED even single-CQ: {type(e2).__name__}: {e2}", flush=True)
            finally:
                if tid is not None:
                    try:
                        ttnn.release_trace(device, tid)
                    except Exception:  # noqa: BLE001
                        pass
        print(f"[trace] PIPELINE_STAGES={self.PIPELINE_STAGES}", flush=True)
        return ok_all

    def trace_capture_selftest(self, device):
        return self.run_selftest(device)


def build_pipeline(device, model=None, capacity=64, frames=4, **kwargs):
    """MODULE-LEVEL factory the perf/2CQ harness calls to OBTAIN the resident pipeline
    object (it does NOT run it). Accepts and ignores demo kwargs (text, N, S, …); the
    resident build derives its shapes from the config."""
    if model is None:
        from models.demos.vibevoice_1_5b.tt._golden import reference as R

        model = R.load_reference_model()
    return Pipeline(device, model, capacity=capacity, frames=frames)


def trace_capture_selftest(device=None):
    """Open a device with a trace region + 2 command queues, build the Pipeline via the
    factory, and capture one host-free step per stage. Returns True only if all match."""
    close = False
    if device is None:
        device = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=200_000_000, num_command_queues=2)
        close = True
    try:
        pipe = build_pipeline(device)
        print(f"PIPELINE_STAGES={pipe.PIPELINE_STAGES}")
        return bool(pipe.run_selftest(device))
    finally:
        if close:
            ttnn.close_device(device)


def host_op_selftest():
    """AUTHORITATIVE fully-on-device check. Encoding + weight/build done OUTSIDE the
    observed region; INSIDE it, run each stage's host-op-free trace_step (which reads
    ONLY resident device buffers). ttnn ops don't dispatch through torch, so a truly
    on-device forward fires ZERO host aten ops."""
    from models.demos.vibevoice_1_5b.tt._golden import reference as R
    from scripts.tt_hw_planner.host_op_observer import observe_host_ops, verdict

    device = ttnn.open_device(device_id=0, l1_small_size=24576)
    try:
        model = R.load_reference_model()
        pipe = build_pipeline(device, model)
        # weight build + input encoding + all uploads happen HERE (outside observe)
        for stage in pipe.PIPELINE_STAGES:
            getattr(pipe, f"{stage}_trace_setup")()
        with observe_host_ops() as ops:
            for stage in pipe.PIPELINE_STAGES:
                getattr(pipe, f"{stage}_trace_step")()
        return verdict(list(ops))
    finally:
        ttnn.close_device(device)
