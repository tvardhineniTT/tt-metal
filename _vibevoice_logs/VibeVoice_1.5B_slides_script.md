# VibeVoice-1.5B on Tenstorrent — Presenter Script

Companion to `VibeVoice_1.5B_experience.pptx` (7 slides). Each section = what to say, the
numbers to hit, and likely questions. All figures are pulled from the actual `tt_hw_planner`
run logs and re-verified benches — nothing is estimated.

**One-line thesis:** *The tool brought up a non-standard TTS model 100% natively on a single
P150, graded it end-to-end (PCC 0.9998), and got us most of the way on perf; together with a
structural trace+2CQ rewrite the tool pointed us to, we reached ~real-time (~2× over eager).*

---

## Slide 1 — Title

**Say:** "This is our experience bringing up VibeVoice-1.5B — a text-to-speech model — on a
single Tenstorrent P150 Blackhole using the `tt_hw_planner` tool. Headline: it runs 100%
natively in TTNN, matches the reference at PCC 0.9998, and generates audio at roughly
real-time."

**Frame the model in one breath:** a Qwen2.5-1.5B language-model backbone, plus acoustic and
semantic tokenizers, plus a diffusion speech head. The LM half is standard; the audio +
diffusion half is the novel, hard part.

**Why this matters:** it's a good stress test of the tool — a multi-part, non-standard
architecture, not a plain transformer.

---

## Slide 2 — Context: the model & why a single P150

**Say:** "Before any device work, the tool does static analysis. Two outputs mattered."

1. **Fit check.** The tool sized the model against the hardware and reported it needs ~2.35 GB
   of ~28.6 GB usable on Blackhole — **FITS comfortably**, 26 GB headroom. *That's how the
   'one chip is enough' decision was made — the tool computed it, we didn't guess.*
2. **Component classification.** It split the model into 25 components: **6 REUSE, 0 ADAPT,
   19 NEW.**
   - **REUSE** = maps directly onto existing Tenstorrent code and is imported unchanged — the
     standard Qwen blocks (attention, MLP, RoPE, RMSNorm).
   - **NEW** = 19 components that need a fresh TTNN port — the audio/diffusion side.

**Key credibility point:** the plan **pre-flagged the two hardest parts** — the Conv1d family
and the iterative diffusion head — as risks. Both graduated anyway. So the tool is honest
about risk, and still cleared it.

- Template: scaffolded from the **XTTS-v2** TTS demo, reusing the Qwen LM building blocks.

**Likely Q:** *"What's a 'component'?"* → A logical building block. 25 components group ~1,001
leaf modules — e.g. `qwen2_decoder_layer` is one component reused 28× in the backbone.

---

## Slide 3 — Stage 1: autonomous bring-up (auto-up + promote)

**Say:** "This stage is fully autonomous. The tool ports one component at a time — an agent
writes the TTNN version, compiles it on the P150, and tests it against the HuggingFace
reference at PCC ≥ 0.99. Only if it matches does it 'graduate.' We wrote no model code here."

**Walk the log:** point at the graduation table — components tick off `1/25 … 19/25`. Call out:
- `qwen2_decoder_layer` (9/25) — the LM transformer block, reused 28× across the backbone.
- `qwen2_model` (10/25) — the full Qwen2.5 backbone.
- `vibe_voice_diffusion_head` (18/25) — the part the planner flagged as riskiest.

**Resumability:** "The flow is resumable. `auto-up` graduated 10/25 (the whole LM half) then
stopped; we ran `promote`, which **skips everything already done** and finished the remaining
9 audio components in **one round with zero failures**."

**Land the result:** **25/25 components on device — 100% native, 0 on CPU, 0 kernels missing.**

**Likely Q:** *"Why did the backbone take ~50 minutes?"* → Every PCC attempt recompiles and
runs the whole 28-layer LM on the device.

---

## Slide 4 — Stage 2: emit-e2e (assemble + independently grade)

**Say:** "Graduating components individually isn't enough — you have to prove the *assembled*
pipeline is correct. That's `emit-e2e`. A builder agent wired the 19 components into the full
TTS pipeline, then an independent fix-loop graded it against three gates."

- **Gate 1 — native TTNN:** no torch/CPU fallback in the forward pass. **PASS.**
- **Gate 2 — coverage:** all 19 graduated modules actually invoked. **PASS.**
- **Gate 3 — correctness:** end-to-end **PCC 0.9998** vs the HF golden. **PASS.**

**The strongest proof:** point at the host-op selftest — **`0 host aten ops`**. "This is the
real answer to 'is it *actually* on device?' — not a component headcount, but a runtime check
that zero operations fell back to CPU."

**Set up the next slide:** "The tool also *validated* trace+2CQ here — but only **per stage, in
isolation** (prefill/decode/diffusion captured host-free at PCC 1.0). The live generation loop
still ran **eagerly**. Closing that gap is the optimize story."

---

## Slide 5 — Stage 3: optimize (tool wins + structural trace+2CQ)

**Say:** "Optimize has two parts: what the tool automated, and the structural work it pointed
us to."

**Part A — the automated tuner.** "It profiled the pipeline to a roofline (baseline 336 ms,
achievable floor 261 ms), saw the time split across eltwise/datamove/matmul, then drove a
lever ladder — grid → dtype → kernels — and kept only PCC-safe wins."
- **Win 1: native `ttnn.rms_norm`** — replaced a hand-written norm chain with one fused
  primitive, applied at all 28 LM layers.
- **Win 2: fused KV-write C++ kernel** — our KV-cache write is a masked-add
  (`cache*(1-onehot) + k*onehot`), which is 4 separate elementwise ops each doing a full DRAM
  round-trip. The tool fused them into **one C++ kernel = one launch, one DRAM pass.**
- Net **+7.8% op-level**, and it honestly reported ~11 other attempts (matmul, tilize, slice,
  layernorm variants) as **no-gain**.

**Part B — the structural insight.** "Crucially, the tool then flagged the remaining cost as
**structural / irreducible** — host-dispatch idle and an eager per-frame loop — *not* something
per-op knobs can fix. That diagnosis is what directed our manual work."

**The structural wins (tool-profiled, PCC-gated) — we did these by hand:**
- **Resident on-device DDPM loop** — killed the per-step host round-trips.
- **Fixed-capacity KV-cache** — turned the LM from O(L²) re-compute into O(1) decode, and
  made the step fixed-shape (the precondition for tracing).
- **Trace + 2CQ folded into `run()`** — captured the per-frame compute into two replayed
  traces + staged inputs on a second command queue.

**Land it:** **RTF 2.22 → ~1.0** — roughly 2× faster, crossing into real-time — with PCC held
at 0.9998.

**Likely Q:** *"Why is trace+2CQ manual — can't the tool do it?"* → The tool *does* trace, but
only stages that are already allocation-stable. It doesn't yet auto-rewrite a host-bound loop
(growing KV-cache, per-frame allocations) into a trace-ready one. We did that restructuring;
then trace+2CQ dropped in. That learning feeds back into the tool.

**Likely Q:** *"Why didn't +7.8% op-level move wall-time much?"* → The op-level win is measured
on a 2-layer profiling window; wall-time is dominated by the diffusion head run S times per
frame plus eager dispatch — which only trace removes.

---

## Slide 6 — Stage 4: demo & verification

**Say:** "Finally, we verified both correctness and performance on real output."

- **Working demo:** text + voice → 24 kHz speech, generated end-to-end on the P150 by the 19
  native stubs. The traced+2CQ path writes the exact bytes a customer would get to a `.wav`
  (5.20 s, 124,800 samples).
- **Correctness re-verified:** `test_e2e_tts_traced` — 19/19 stubs native, **PCC 0.9998**,
  PASSED (fresh run, after the optimize commits — so no regression).
- **Performance verified fairly:** best-of-3 bench, both paths forced to the **same 39
  diffusion frames** (apples-to-apples). **eager RTF 2.03 → traced+2CQ RTF 1.01, 2.01×.**

**Honesty note (say it, it builds trust):** "At S=20 diffusion steps we're right at the
real-time line — ~1.0, marginally over. Real-time with margin comes from fewer diffusion steps
or the bf16 pass on the next slide."

---

## Slide 7 — Takeaway: what the tool did well + what's next

**Say — the four positives:**
1. Brought up a **non-standard model 100% native**, PCC-verified, largely hands-off.
2. **Independently graded** end-to-end — `0 host aten ops`, PCC 0.9998 — real proof, not a
   headcount.
3. **Rigorous optimizer** — roofline-profiled, tried a full ladder, kept only verified wins,
   and correctly flagged the rest as structural.
4. **Together we reached ~real-time** on a single Blackhole (~2× over eager).

**The honest limitation (frame as a learning, not a failure):** the optimizer traces stages
that are already allocation-stable; it doesn't yet automatically restructure a host-bound loop
into a trace-ready one — we did that by hand for VibeVoice. That's exactly the kind of pattern
we're feeding back to refine the tool.

**Next steps:** bf16 diffusion-head pass (compute is fp32 today — untapped headroom) and Tracy
op-level validation to push S=20 comfortably under RTF 1.0.

**Close:** "Net — a positive, productive experience: a real, multi-part TTS model running at
~real-time on one Blackhole chip, with a clear, verified path to more."

---

## Appendix — numbers cheat-sheet (for Q&A)

| Metric | Value |
|---|---|
| Components graduated | 25/25 (100% on device, 0 CPU) |
| Kernels missing | 0 |
| e2e correctness | PCC 0.9998 vs HF golden |
| On-device proof | 0 host aten ops |
| Optimize (op-level) | 336 → 310 ms, +7.8%, 2 wins committed |
| Optimizer attempts | ~13 across 10 op types (2 win, rest no-gain) |
| RTF eager | 2.03 (2.22 at S=20 in the earlier bench) |
| RTF traced+2CQ | 1.01 (135 ms/frame; budget 133 ms) |
| Speedup (traced vs eager) | ~2.0× |
| Audio verified | 5.20 s @ 24 kHz, 124,800 samples |

**Five real optimizations landed (2 tool + 3 structural):**
1. native `ttnn.rms_norm` (tool, auto)
2. fused KV-write C++ kernel (tool, auto)
3. resident on-device DDPM loop (manual, tool-profiled)
4. fixed-capacity KV-cache, O(L²)→O(L) (manual)
5. trace+2CQ folded into `run()` (manual; tool traced the stages)
