# VibeVoice-1.5B bring-up on P150 — run & experience notes

Host `sjc-snva-tp101` · Repo `/local/ttuser/teja/tt-metal` · Branch `tvardhineni/models_bringup`
Tool: `scripts/tt_hw_planner` (automated HuggingFace → TTNN bring-up).

---

## VibeVoice-1.5B — Scorecard (single chip / 1×1)

| Metric | Value |
|---|---|
| Model | `microsoft/VibeVoice-1.5B` (Qwen2.5-1.5B LM + diffusion speech head), fp32 |
| Hardware | P150 Blackhole, single chip, mesh 1×1 |
| Mesh / TP / DP | 1×1, TP=1, DP=1 |
| On-device | Neural compute True · host = token argmax + generation control only |
| Per-frame latency (traced+2CQ, S=20, bf16 head+LM, channels-last vocoder) | 121.0 ms/frame |
| RTF (S=20, 24 kHz) | traced+2CQ **0.907** · eager 2.03 (**2.24×** speedup) |
| e2e latency (5.20 s audio, N=39/S=20) | 4718 ms (traced+2CQ) · 10554 ms (eager) |
| e2e fidelity | waveform PCC **0.99932** vs HF golden · 19/19 stubs native TTNN |
| Trace + 2CQ | **Full** — folded into `pipeline.run()` (2 traces + CQ1 staging), e2e PCC-gated |
| Audio | 5.20 s @ 24 kHz — "Speaker 0: Hello there, this is a test." |

_Frame budget = 133.3 ms (3200 samples @ 24 kHz); per-frame cost is dominated by the diffusion
head × S, so RTF < 1 is reached at S ≲ 15. Device-vs-host compute split pending Tracy (open item)._

---

## Model details

- **Model:** `microsoft/VibeVoice-1.5B` — open-source **Text-to-Speech**.
- **Size:** 2.70 B params, 5.41 GB weights (bf16).
- **Architecture:** a **Qwen2.5-1.5B** language-model backbone + an acoustic/semantic
  tokenizer + a diffusion speech head. The LM half is standard; the tokenizer + diffusion
  half is the novel part.
- **Family status in the tool:** `model_type='vibevoice'` is **not a known arch** → treated as
  a **new family**, and it does **not** load through plain `AutoModel` (custom modeling code).

---

## Hardware choice

- **Chip:** a single **Tenstorrent P150** (`p150a`, Blackhole, 32 GB). It's the only device on
  the box (`/dev/tenstorrent/0`), so the mesh is one chip.
- **How we expressed it to the tool:** `--box QB2 --mesh 1,1`.
  The tool has no dedicated single-P150 entry; `QB2` is its **Blackhole** box (32 GB/chip) that
  supports the **`(1,1)` single-chip** shape — so `QB2 @ 1,1` *is* exactly one P150.
- **Why it's enough:** the `plan` fit-check says VibeVoice on Blackhole uses only ~2.35 GB of
  ~28.6 GB usable → **FITS comfortably (26 GB headroom)**. No need for more chips.
  (The tool's headline pick was `N150`, but that's a Wormhole box we don't physically have.)

### Closest template
`models/demos/qwen3_tts/` — the Qwen-family TTS scaffold. Chosen because VibeVoice's backbone
**is Qwen2.5**, so it reuses the LLM building blocks the tool already supports and gives the
right speech `demo/ tt/ tests/` layout instead of starting from nothing.

### Performance target
- **Correctness first:** each component must match the HF reference at **PCC ≥ 0.99**
  (≥ 0.95 end-to-end) before it counts as "graduated" — that's the bring-up goal.
- **Speed after:** the later `optimize` stage drives the working pipeline toward the
  **Blackhole hardware roofline** (grid → dtype → kernels), keeping only verified speedups.
  For a TTS model the practical aim is **generating audio at/above real-time** on the single
  P150. (Bring-up must finish first; optimize is step after.)

---

## The run

- **Started:** ~**6:05 PM** (local), launched inside a tmux session so it survives disconnects.
- **Command:**
  ```
  python -m scripts.tt_hw_planner auto-up microsoft/VibeVoice-1.5B --box QB2 --mesh 1,1
  ```
- **Follow it:** `tail -f _vibevoice_logs/latest.log`  or  `tmux attach -t vibevoice`.

## What it's doing / how the run has gone

- **Planning was clean:** recognized the model as TTS, confirmed the Blackhole fit, matched the
  Qwen-TTS template, and reported the **Qwen LLM blocks as drop-in (9 ready / 0 missing)** with
  all kernel/shape/TP constraints passing.
- **New-family onboarding:** since VibeVoice won't load via `AutoModel`, the tool synthesized a
  reference loader to walk the module tree — the expected path for an unknown architecture.
- **Input capture was partial:** it captured **real HF inputs for 3 of 19 components**. The
  audio side didn't capture cleanly (the generic driver guessed image-shaped inputs, and the
  custom tokenizer didn't convert during capture), so the remaining components fall back to
  synthesized inputs for their correctness tests — lower confidence on the audio/diffusion
  pieces than on the LLM pieces.
- **Now in the bring-up loop:** the Claude agent is porting components one at a time
  (currently the first component), PCC-testing each on the P150 and graduating the ones that
  match. Nothing has stopped or errored out the run.

## What we changed
- Created `_vibevoice_logs/` (logs only) and started tmux session `vibevoice`.
- **No source-code edits** — the tool generates the `models/demos/.../VibeVoice-1.5B/` demo
  folder itself as it runs.

---

## Progress updates

- **~6:38 PM — first component graduated.** `block1_d` passed its on-device PCC test →
  **1/25 components on device, 24 to go.** Confirms the loop and the P150 device path work
  end-to-end. Scope note from planning: 25 discovered components (~1001 leaves) spanning the
  acoustic + semantic tokenizers, the Qwen LM, and the diffusion head; 19 are NEW ports.
- **~6:44 PM — 2nd component graduated.** `convlayer` passed on-device PCC →
  **2/25 on device, 23 to go.**
- **~6:48 PM — 3rd component graduated.** `f_f_n` (feed-forward) passed →
  **3/25 on device, 22 to go.** Cadence has picked up (~3–5 min per component now that the
  first-component scaffolding is established).
- **~6:52 PM — 4th component graduated.** `feed_forward_network` passed →
  **4/25 on device, 21 to go.** Still zero failures/decompositions.
- **~6:58 PM — 5th component graduated.** `final_layer` passed →
  **5/25 on device, 20 to go** (~19 min elapsed, clean streak continues).
- **~7:02 PM — 6th component graduated.** `head_layer` passed →
  **6/25 on device, 19 to go** (~23 min elapsed). 6-for-6, no failures.
- **~7:08 PM — 7th component graduated.** `norm_conv1d` passed →
  **7/25 on device, 18 to go** (~29 min elapsed). Notable: this is one of the **Conv1d
  variants the planner flagged as risky** (not covered by existing REUSE/ADAPT) — graduated
  cleanly anyway.
- **~7:14 PM — 8th component graduated.** `norm_conv_transpose1d` passed →
  **8/25 on device, 17 to go** (~35 min elapsed). The transpose-conv sibling of #7 — the
  flagged Conv1d/ConvTranspose1d family is porting well, not falling back to CPU.
- **~7:19 PM — first snag (auto-recovered).** The agent on **`qwen2_decoder_layer`** (the big
  Qwen LM block, repeated 28×) ran ~60 min / 171 tool calls without completing, so the
  **cc-watchdog killed the wedged agent (`consecutive=1/2`) and retried** the same component.
  Not a failure — the built-in recovery path; graduations hold at **8/25**. Expected, since
  this is a far heavier component than the small conv/FFN pieces cleared so far.
- **~7:24 PM — 9th component graduated (the big one).** On the retry, **`qwen2_decoder_layer`**
  passed on-device PCC → **9/25 on device, 16 to go** (~45 min elapsed). Most significant win
  so far: it's the Qwen LM block reused **28×** in the backbone, and it recovered cleanly right
  after the watchdog wedge. The core LM compute is now native.
- **~8:13 PM — 10th component graduated (the long pole).** `qwen2_model` passed →
  **10/25 on device, 15 to go** (~94 min elapsed). This is the full Qwen2.5 backbone
  (embedding + all 28 decoder layers + norm + LM head) running natively at PCC ≥ 0.99 — the
  single heaviest component. It alone took ~49 min because each PCC attempt compiles+runs the
  whole LM on device. The entire language-model half of VibeVoice is now on the P150.

---

## Run ended — auto-up INCOMPLETE (exit 0), ~8:19 PM

- **Result: 10/25 graduated** (native, PCC-verified). Counting the **6 REUSE** modules that
  already map to existing tt code, the **compute split is 16/25 on device (64%), 9/25 on CPU
  (36%)**.  Breakdown: `REUSE=6 · NEW-native=10 · NEW-fallback(CPU)=9`.
- **What's native vs. not:** the **entire language-model half is on device**. The **9 still on
  CPU are the audio/diffusion side** — acoustic/semantic tokenizer models, connectors, and the
  diffusion head — i.e. exactly the components that had the **capture gap** (tested on
  synthesized inputs, not real activations).
- **Why it stopped:** the final component's agent wedged twice consecutively
  (`cc-watchdog … consecutive=2/2 → abandoning`), so the cc round ended and auto-up reported
  **INCOMPLETE — iteration budget capped**. Normal stopping point, not a crash (exit 0).
- **Work preserved:** overlay captured (**103 LLM deltas**); worktree kept at
  `/tmp/tt_hw_planner_microsoft_VibeVoice-1.5B_1783465526`; full report at
  `…/models/demos/vibevoice_1_5b/RUN_REPORT.md`.

### Next step
Resume the remaining 9 with `promote` (graduated components are skipped):
```
python -m scripts.tt_hw_planner promote microsoft/VibeVoice-1.5B --box QB2 --mesh 1,1
```
Recommended first: fix capture so the audio components get **real** inputs (acoustic dim 64 /
semantic 128 / LM hidden 1536) instead of synthesized — that directly attacks why those 9 kept
wedging. Then `emit-e2e` once they graduate, then `optimize`.

---

## Capture fix — custom VibeVoice driver (what I did, ~8:20–8:45 PM)

**Goal:** the 9 not-graduated components are all on the audio side (acoustic/semantic
tokenizers, connectors, diffusion head). They kept failing partly because capture only got
**real inputs for 3/19** — the generic capture driver assumed a *vision* model (fed image-shaped
`pixel_values` into the audio stack) and couldn't build VibeVoice's fiddly speech-mask forward,
so those components were PCC-tested on **synthesized** inputs.

**What I investigated:**
- The tool's capture framework (`capture_drivers.py`, `auto_capture_driver_onboard.py`): a fix
  is a small file in `scripts/tt_hw_planner/learned_drivers/` exposing `driver(model)`, matched
  by model class name, that just has to run a forward so capture hooks fire.
- VibeVoice's real modeling source (`vibevoice/modular/modeling_vibevoice.py`): top class is
  **`VibeVoiceForConditionalGeneration`**, with audio sub-stacks under `.model` —
  `acoustic_tokenizer`, `semantic_tokenizer`, `acoustic_connector`, `semantic_connector`,
  `prediction_head`. The monolithic training `forward` needs mutually-consistent speech
  tensors + masks (the exact thing the generic driver couldn't synthesize).
- How the tool loads VibeVoice: a synthesized `tests/pcc/_reference_loader.py` (handles the
  transformers-vs-pip double-registration and the meta-tensor `from_pretrained` issue).

**What I wrote:** `scripts/tt_hw_planner/learned_drivers/vibevoiceforconditionalgeneration.py`
— a driver that exercises **each audio sub-stack directly** with config-correct shapes
(audio `[1,1,L]`; connectors 64/128 → 1536; diffusion head `noisy[N,64]` + `timesteps[N]` +
`condition[N,1536]`), each call isolated in its own try/except. This is far more robust than
reconstructing the training forward.

**Validation (local, CPU):** loaded the real model via the tool's reference loader, hooked
every submodule, ran the driver — **all 5 audio components fired**, and **946 / ~1001 leaf
modules** fired total (vs 3/19 before). Probe: `_vibevoice_logs/_driver_probe.py`.

**Why this helps promote:** `_preflight_capture_real_inputs` re-captures every *pending*
(ungraduated) component on each run (it does not reuse stale captures), and capture tries the
custom Layer-3 driver first. The driver is now registered (confirmed it loads + matches
`VibeVoiceForConditionalGeneration`), so `promote`'s capture will feed the 9 audio components
**real** activations instead of synthesized ones.

**Next:** launching `promote` (QB2 / 1,1) with the driver in place.

### Result — capture fix confirmed working on promote (~8:40 PM)
`promote`'s preflight used the new driver and captured **9/9 pending components with REAL
inputs** (was 3/19):
```
[preflight] running HF model once to capture REAL IO tensors for 9 pending component(s)
[capture] loaded 3 learned driver(s)
[capture] generic-driver: custom_driver[_registered_driver]: ok
[capture] vibe_voice_acoustic_tokenizer_model / vibe_voice_semantic_tokenizer_model /
          tokenizer_encoder / tokenizer_decoder / s_conv1d / s_conv_transpose1d /
          speech_connector / vibe_voice_diffusion_head / timestep_embedder  — captured
[preflight] captured 9/9 components; per-component PCC tests will use real inputs
```
Promote replayed the 10 already-graduated components and is now iterating the audio side
(starting `s_conv1d`) with genuine activations. Running in tmux `vv_promote`, log
`_vibevoice_logs/promote_latest.log`.

### Promote progress
- **~8:43 PM — `s_conv1d` graduated** → **11/25 on device, 14 to go** (02:07 into promote).
  First audio-side component to clear post-capture-fix, and it went fast on real inputs —
  the intended payoff of the driver.
- **~8:55 PM — `s_conv_transpose1d` graduated** → **12/25 on device, 13 to go** (13:42 in).
  Second audio-tokenizer conv cleared on real inputs.
- **~8:59 PM — `speech_connector` graduated** → **13/25 on device, 12 to go** (17:21 in).
  This is the `SpeechConnector` behind the earlier `acoustic_connector` 64×768-vs-64×1536
  mat-mul error — fixed now that it gets correctly-shaped real inputs (64/128 → 1536).
- **~9:03 PM — `timestep_embedder` graduated** → **14/25 on device, 11 to go** (21:25 in).
  First piece of the diffusion head (timestep conditioning) — encouraging for the
  planner-flagged risky component.
- **~9:07 PM — `tokenizer_decoder` graduated** → **15/25 on device, 10 to go** (25:54 in).
  Acoustic tokenizer's decoder (waveform reconstruction) now native.
- **~9:13 PM — `tokenizer_encoder` graduated** → **16/25 on device, 9 to go** (31:38 in).
  Acoustic tokenizer's encode path (audio → latents) now native, pairing with the decoder.
- **~9:19 PM — `vibe_voice_acoustic_tokenizer_model` graduated** → **17/25** (38:29 in). The
  full acoustic tokenizer aggregate.
- **~9:24 PM — `vibe_voice_diffusion_head` graduated** → **18/25** (43:41 in). The
  planner's riskiest component (iterative diffusion sampling) — native on real inputs.
- **~9:24 PM — `vibe_voice_semantic_tokenizer_model` graduated** → **19/25** (47:46 in).

### ✅ Bring-up COMPLETE (exit 0, ~9:24 PM)
```
BRING-UP (cc) DONE for microsoft/VibeVoice-1.5B
  rounds=1  graduated=19
  compute split (TT device vs CPU): 25/25 on device (100%), 0/25 on CPU (0%)
    on device : REUSE=6  ADAPT=0  NEW-native=19  NEW-partial-CPU=0
    on CPU    : NEW-fallback=0
  operations: 25/25 on device (100%)
  RUN ENDED: bring-up complete — gate can_stop (all graduated); pending=0, kernel-missing=0
```
- **Every component of VibeVoice-1.5B now runs natively on the single P150** — the whole model,
  LM + acoustic/semantic tokenizers + connectors + diffusion head, PCC-verified at ≥0.99.
- The capture fix was the unlock: it took the audio side from 3/19 real inputs to 9/9, and all
  9 pending components graduated in a single promote round (rounds=1) with no wedges.

### Next steps
1. `python -m scripts.tt_hw_planner emit-e2e microsoft/VibeVoice-1.5B` — wire the graduated
   components into the full TTS pipeline and grade it end-to-end.
2. `python -m scripts.tt_hw_planner optimize microsoft/VibeVoice-1.5B --devices single` — tune
   performance on the P150 (toward real-time audio).

---

## emit-e2e (pipeline build + grade) — in progress

- **Launched ~9:40 PM** in tmux `vv_e2e`, log `_vibevoice_logs/emit_e2e_latest.log` (opus model,
  e2e gate PCC ≥ 0.95).
- **BUILDER** phase ran ~9:40–10:57 PM (~75 min, 100+ tool calls) and **finished (exit 0)** —
  the 25 graduated components are wired into the full TTS pipeline.
- Now in **PHASE 3: e2e harness fix-loop** (cc engine) — runs the assembled pipeline against the
  end-to-end gate (Gate 1 no torch fallback · Gate 2 every graduated module invoked ·
  Gate 3 PCC ≥ 0.95) and fixes any gaps. This is the true end-to-end verification.

### ✅ emit-e2e PASSED (exit 0, ~11:19 PM) — full model verified on TTNN end-to-end
The independent grade/fix loop built the TTS pipeline (`models/demos/vibevoice_1_5b/tt/pipeline.py`,
one task head `tts`: text+voice → 24 kHz speech) and measured it on the P150:
- **Gate 1 (native ttnn): PASS** · **Gate 2 (19/19 graduated modules invoked, missing=[]): PASS**
- **Gate 3 (end-to-end PCC): PASS = 0.9998** — per-stage: hidden 0.997, latents 0.998,
  audio 0.987, semantic 0.9998, feedback 0.9998; TT token schedule == HF.
- **host-op selftest: `on_device=True, 0 host aten ops`** — *the real proof the model runs
  fully on device with NO torch/CPU fallback in the forward* (answers "is it really on TTNN?"
  beyond the component headcount).
- Trace + 2-CQ: prefill/decode/diffusion captured host-free (trace PCC 1.0); **vocode** degraded
  to single-CQ (acoustic decoder conv zero-padding isn't trace-capturable) — still PCC 1.0, a
  perf note not a correctness gap.
- **Final gate run: 3 passed** (`test_e2e_tts`, `test_trace_capture`, `test_host_free`).

**Bottom line: VibeVoice-1.5B runs fully on the single P150 in native TTNN, end-to-end PCC 0.9998.**

### Next steps
1. (optional) run the demo for a human listen: `demo/demo_tts.py`.
2. `optimize` on the P150 toward real-time (grid → dtype → kernels), incl. recovering the
   vocode trace-capture (single-CQ degrade today).

## Running the demo (`demo/demo_tts.py`) — bug found + fixed (~11:20 PM)

Ran the emitted demo on the P150 to actually synthesize speech:
```
./python_env/bin/python -m models.demos.vibevoice_1_5b.demo.demo_tts \
    --text 'Speaker 0: Hello there, this is VibeVoice running on a Tenstorrent Blackhole.' \
    --frames 6 --ddpm-steps 5 --out _vibevoice_logs/vibevoice_tt.wav
```

**First run: the pipeline ran fully on device** — token schedule TT == HF, per-stage PCCs
printed (hidden 0.988, latents 0.921, audio 0.960, semantic 0.998, feedback 0.996; these are
lower than the e2e grade because the demo uses a different seed/inputs) — **but it crashed at
the very last step and wrote no WAV**:

```
TT_FATAL: cq_id 0 is out of range
  ... in demo_tts.py main() -> P._th(res["waveform_tt"]) -> ttnn.to_torch -> from_device
RuntimeError: ... id < mesh_command_queues_.size()
```

**Root cause (a real bug in the emitted demo, not a device issue):** the demo converted the
device-resident `waveform_tt` to a torch tensor *outside* the `try/finally`, i.e. **after
`ttnn.close_device(device)` had already run**, so `to_torch` tried to pull a tensor off a
closed device. (Also note: the original launcher piped through `tee`, so the shell reported
`EXIT_CODE=0` from `tee` and masked Python's crash — misleading.)

**Fix:** pull the waveform to host *before* the device closes (move the `_th` conversion inside
the `try` block):
```python
try:
    res = P.run_tts(device, model, processor, inputs=inputs, N=args.frames, S=args.ddpm_steps, golden=golden)
    wav = P._th(res["waveform_tt"]).reshape(-1)   # pull to host BEFORE close_device
finally:
    ttnn.close_device(device)
```
**Second run (after the fix): SUCCESS.** The demo synthesized speech on the P150 and wrote the
WAV cleanly (`EXIT_CODE=0`, JIT cache 100% hits on the warm run):
```
token schedule TT == HF = [151654, 151654, 151654, 151654, 151654, 151654]
wrote 19200 samples (0.80s) to _vibevoice_logs/vibevoice_tt.wav   (38 KB, 24 kHz mono)
e2e PCC = 0.960
```
The demo's PCC (0.960) is lower than the emit-e2e grade (0.9998) because the demo uses a
different seed / default voice sample and a short horizon (`--frames 6 --ddpm-steps 5`); it's
still a correct on-device synthesis. Output audio: `_vibevoice_logs/vibevoice_tt.wav`.

### Why the demo clip is an unlistenable ~1s blip (expected, not a TT bug)
The emitted demo reuses the **bring-up correctness harness**, not VibeVoice's real generation:
- the "voice prompt" is a synthetic 130/320 Hz sine tone (`default_voice_sample()`), not a voice;
- generation is capped to `N=6` frames (~0.8s) and `S=5` DDPM steps, greedy, `cfg_scale=1.0`;
- the whole path exists to prove **numerical equivalence to the HF golden** (PCC), which it does
  — stock HF at these same settings produces the same blip. It never targeted audio quality.

### Hearing "real" speech — `_vibevoice_logs/real_tts.py`
Tried VibeVoice's stock `model.generate()` on CPU first — it **fails against transformers 5.x**
(`GenerationMixin._prepare_generation_config() takes 2 positional arguments but 3 were given`),
exactly the version-skew the golden's docstring documents (why they hand-rolled the loop).
So instead drove the **same faithful reference loop uncapped** (`N_MAX=400`, LM stops itself)
with the config's real **20 DDPM steps**. Result: LM emitted 39 speech frames then a stop token,
**5.20s / 124,800 samples** → `_vibevoice_logs/vibevoice_real.wav` (also `~/vibevoice_real.wav`).
Timbre is still synthetic (no real speaker file on disk; `cfg_scale=1.0`), but it's a full-length,
proper-step utterance rather than the harness blip.

## Pre-optimize BASELINE (eager path) — set before touching `optimize`

**Output verification (signal stats):**
| file | dur | rms | active | zero-cross |
|------|-----|-----|--------|-----------|
| `vibevoice_tt.wav` (harness N=6/S=5) | 0.80s | 0.079 | 9.9% | 271/s (sparse blip) |
| `vibevoice_real.wav` (uncapped N=37/S=20) | 5.20s | 0.108 | 61.8% | 1854/s (speech-like) |

**Is the inference path trace+2CQ enabled? NO — it runs EAGER today.** Trace+2CQ is implemented
and *validated per-stage in an isolated self-test* (`trace_capture_selftest`/`host_op_selftest`:
prefill/decode/diffusion host-free trace PCC 1.0, vocode single-CQ fallback). But the real
generation loop `VibeVoiceTTS.run()` (used by demo + e2e) is written correctness-first:
- **eager** op dispatch (no `begin/execute_trace` in the loop),
- **no KV cache** — the LM is re-run full-recompute over the whole growing sequence every token,
- the **diffusion loop round-trips host↔device every DDPM step** (`_tt(speech)` up, `_th(eps)` down,
  host scheduler step) → S host round-trips per frame.

**Measured device latency (P150, warm/compiled, median of 3):**
| config | frames | device latency | audio | RTF (audio/compute) | per-frame |
|--------|--------|----------------|-------|---------------------|-----------|
| N=6, S=5   |  6 |  1.65s |  0.80s | **0.484×** | 0.276s |
| N=39, S=20 | 37 | 11.98s |  4.93s | **0.412×** | 0.324s |

Per-stage (device-synced, S=20, one frame): prefill LM (seq=73) 0.068s · diffusion frame
(20 steps, host round-trips) 0.091s · acoustic decode (vocode) 0.083s · semantic encode 0.081s.

**Baseline verdict: ~0.4–0.48× real-time (i.e. ~2–2.4× slower than real-time).** Biggest
optimize levers, in order: (1) keep the DDPM loop resident on-device (kill the 20 host round-trips
/frame) + enable trace, (2) KV-cache the LM decode (today O(L) recompute per token), (3) trace+2CQ
the run loop, (4) recover the vocode trace-capture (single-CQ today).

## Checkpoint commit (before optimize)
`bdf6fcc19f models/demos/vibevoice_1_5b: land VibeVoice-1.5B TTNN bring-up + e2e + baseline`
— 136 files (pipeline, demo, tests, capture driver, `_vibevoice_logs/` report+scripts+wavs).
`_captured/*.pt` (21M) left untracked per repo `*.pt` ignore; not pushed.

## optimize — launched overnight (~12:01 AM, tmux `vv_opt`)
```
python -m scripts.tt_hw_planner optimize models/demos/vibevoice_1_5b \
  --box QB2 --mesh 1,1 --devices 0 \
  --pcc-test .../tests/e2e/test_e2e_tts.py::test_e2e_tts --engine cc --max-rounds 6
```
- Log: `_vibevoice_logs/optimize_latest.log`. In-place (planner-emitted); `startup_reset` restores
  to the checkpoint `bdf6fcc19` on each reset, so our committed work is the safety net.
- PCC gate = the e2e test at threshold **0.95** (perf workload auto-generated from it).
- Preflight OK: env_check p150a/blackhole/130 cores, agent_sdk healthy, using `claude` login creds.

### optimize RESULT (~5:30 AM) — no speedup (1.00×), and WHY
Summary: `baseline 447.13 ms -> final 447.13 ms (+0.0%, 1.00x)`, **0 kernel attempts, 0 wins**.
Checkpoint `bdf6fcc19` intact (nothing committed/mutated). Two things caused this:

1. **Environment blocker (primary): `/tmp` / root fs hit 100% full overnight.** The agent
   transcript shows tracy-csvexport crashing with SIGABRT/ENOSPC ("temp filesystem completely
   full, 0MB free"); the agent spent its session diagnosing disk instead of optimizing, so no
   levers were tried. Root cause: `perf_automation/runs/` dumps ~10–15 GB of tracy profiles per
   run and the 914 GB root fs was already ~97% full. Freed 23 GB by deleting the two finished
   optimize run dirs (now 94% / 53 GB free).
2. **Structural ceiling (the real story): the pipeline is NOT fully on-device.** Scorecard:
   `fully on device: NO -> trace + 2CQ blocked; host round-trips: ttnn.from_torch`. Our
   `VibeVoiceTTS.run()` shuttles tensors host↔device inside the loop (per-DDPM-step `_tt`/`_th`,
   per-frame `ttnn.from_torch`), which BLOCKS trace+2CQ — the cc engine's main structural lever.
   The per-op knob/kernel tuner (grid/dtype/cpp) cannot fix a host-loop structure, so even a
   disk-clean re-run would yield little.

**Conclusion:** the real speedup is a MANUAL structural rewrite of `tt/pipeline.py`, not automated
knob-tuning: (1) keep the DDPM diffusion loop resident on-device (drop per-step host round-trips),
(2) keep the AR loop resident + add KV cache (today it's full-recompute, no cache), (3) then enable
trace+2CQ in the run loop, (4) recover the vocode trace-capture. All guarded by the e2e PCC ≥ 0.95
gate + our `bench_baseline.py` RTF measurement (baseline ~0.4× real-time).

### tt-lang rung — why it's unavailable here (checked, can't fix on this box)
Investigated whether we're stale/misconfigured: **we're not.** Repo is up to date — `0` commits
behind `upstream/feature/tt-hw-planner` (we're 7 *ahead* with local work), and we already have the
`optimize: tt-lang resilience` commit. The real reason: **`tt-lang` is a separate pip wheel that
ships cp312-only** (verified every release 1.0.1→1.1.5 on PyPI is `cp312` wheels, no cp310, no
sdist), but this tt-metal venv is **CPython 3.10.19** (`uv`-managed) with a locally-built `ttnn`.
So the wheel won't install here; the "other machine" that had tt-lang enabled is on Python 3.12.
Enabling it would require migrating the whole tt-metal/ttnn build to 3.12 (multi-hour rebuild +
re-verify) — out of scope for tonight and unnecessary: the optimize ladder is
`grid → dtype → tt-lang → cpp`, tt-lang is only rung 3, and our biggest wins (resident on-device
DDPM loop, KV cache, trace+2CQ) are structural host-loop transforms + grid/dtype/cpp rungs, none of
which need tt-lang. Restarted the overnight run without it (new log `optimize_latest.log`).

## Manual structural optimize — Step 1: resident on-device diffusion loop

Started the manual rewrite of `tt/pipeline.py`, gated on the e2e PCC test (threshold 0.95) with
before/after captured every step.

**Pre-change baseline (gate green):** e2e PCC **0.9998** (stage latents 0.99845, audio 0.98721,
semantic 0.99980), 66 s. Log `_vibevoice_logs/e2e_before.log`.

**What Step 1 changed.** The DDPM sampler (`_sample_latent`) used to round-trip host↔device every
solver step: upload `speech`, upload the timestep, run the on-device head, **download `eps`**, then
run the scheduler's `.step()` on host — 2 transfers × S steps × N frames, and the final latent came
back to host and was re-uploaded twice (for the vocoder and the connector). We discovered the
reference scheduler is a `DPMSolverMultistepScheduler` (**dpmsolver++, order-2, midpoint,
v_prediction** — *not* plain DDPM, and *not* epsilon; the `v_prediction` was caught by an assertion
on the first run). Because every per-step coefficient is a **scalar** function of the fixed timestep
schedule, and each update is a linear combination of on-device tensors (`sample`, `eps`, the x0
history), we ported the solver to TTNN: extract the scalars once from the host scheduler
(`_dpm_schedule`), then run the whole loop resident on device (scalar-weighted `ttnn` add/sub/mul),
keeping the latent on-device to feed the vocoder/connector with **zero per-step round-trips**.

**After Step 1 (gate green):** e2e PCC **0.99983** — numerically identical, and stage `latents`
PCC actually nudged **up** 0.99845 → 0.99857 (staying resident avoids the host float32 round-trip).
All 19 graduated stubs still invoked. Log `_vibevoice_logs/e2e_after_ddpm.log`.

**RTF impact — the honest result: ~0×.** N=39/S=20 went 11.98 s → 12.36 s (within noise); the
diffusion stage measured 0.091 s → 0.094 s. **The per-step round-trips of tiny `[1,64]` tensors
were never the bottleneck.** Per-frame time (~0.325 s) is COMPUTE-bound and split roughly evenly
across LM recompute (0.068 s, grows with sequence), diffusion head ×20 (0.094 s), acoustic decode
(0.083 s), semantic encode (0.081 s) — all eager op-dispatch, not data movement. So Step 1's payoff
is **structural, not latency**: the diffusion stage is now fully resident/traceable and two
`from_torch` calls per frame are gone from the hot path (needed for the trace+2CQ "fully on device"
gate). It is PCC-safe with no downside, so it stays.

**Re-scoped plan from this measurement.** Because we're compute-bound, the real levers are (a) LM
**KV-cache** (turn O(L) full-recompute into O(1) decode — a large, risky rewrite of the graduated
`qwen2_decoder_layer`/`qwen2_model` stubs; modest standalone win, ~0.4→~0.5× RTF), (b) **trace** the
fixed-shape per-frame op sequence to kill eager-dispatch overhead (needs KV-cache for a fixed LM
shape + host argmax handling), and (c) the now-unblocked **automated per-op tuner** (grid/dtype on
the conv-heavy decode/semantic matmuls). None of these individually reaches real-time; getting
there needs KV-cache + trace + per-op tuning together.

## Automated per-op tuner — result (1 win, per-op headroom exhausted)

Ran the automated `optimize` tuner on the resident pipeline (`TT_PERF_TRACE=0` to dodge the
trace-replay teardown crash + shrink the Tracy profile). It profiled the 2-layer coverage window
at **~30.9 % host-dispatch idle, ~35 % datamove (incl. ~70 ms layout-churn / tilize↔untilize),
~25 % matmul, ~9 % other compute**, then made **11 kernel attempts**:

| attempt | op | result |
|---|---|---|
| BinaryNg (eltwise) ×2 | C++ eltwise | no win (332.9 ms) |
| Untilize/Tilize/Slice ×4 | layout-churn probes | no win — churn is **structural** to the tap-accumulate conv stubs, not knob-tunable |
| Matmul 96×1536×8960 / 96×8960×1536 ×4 | C++ matmul variants | no win / worse (446 ms) |
| **ReduceDeviceOperation** | **fuse manual RMSNorm → native `ttnn.rms_norm`** | **WIN: 332.9 → 328.1 ms (~1.4 %)** ✔ committed `320db27540` |

**Verdict: per-op tuning is exhausted.** The one durable win (native RMSNorm, applied at every one
of the 28 `qwen2_decoder_layer` call sites) is committed. Every other attempt confirmed empirically
what Step 1's timing implied: the remaining cost is **structural** — host-dispatch idle (fixed by
trace+2CQ) and layout-churn/matmuls baked into the eager per-token recompute (fixed by KV-cache +
re-authoring conv stubs), none reachable by per-op knobs/dtypes/basic kernels. So we stopped the
tuner and moved to the structural rewrite below.

## Manual structural optimize — Step 2: LM KV-cache (in progress)

**Why.** `VibeVoiceTTS.run()` re-runs the **entire** 28-layer LM over the whole growing `embeds`
sequence every single step (`hidden = self.qwen(inputs_embeds=embeds)`, then `embeds =
concat(embeds, feedback)`), i.e. **O(L²)** total LM work for an L-token generation and a *variable*
LM input shape (which also blocks tracing). A KV-cache makes each decode step consume only the **one
new** token (fixed shape `[1,1,1536]`), attending over cached K/V — **O(L)** total and trace-ready.
For causal attention the last position's hidden state is *identical* whether computed from the full
resequence or from cache, so this is **PCC-neutral by construction** (verified against the e2e gate).

Implemented opt-in (`use_cache`/`past_key_values`) so the isolated per-component PCC harnesses
(which call the stubs with no cache) are byte-for-byte unchanged.

**What changed (3 files, all opt-in):**
- `_stubs/qwen2_decoder_layer.py` — `forward(..., past_kv=None, use_cache=False)`: appends the new
  tokens' post-RoPE K / pre-RoPE V (pre-`repeat_kv`) onto `past_kv`, attends the new queries over the
  full cached K/V, and returns the updated `(k_all, v_all)` when `use_cache`. Defaults reproduce the
  original path byte-for-byte.
- `_stubs/qwen2_model.py` — `forward(..., past_key_values=None, use_cache=False)`: tracks `past_len`,
  builds RoPE for the new positions only, **omits the causal mask on a single-token decode step**
  (a lone query attends all cached keys), threads per-layer cache in/out.
- `tt/pipeline.py::VibeVoiceTTS.run()` — prefill the prompt **once** (`use_cache=True`), then each
  step feeds only the single new token embed `[1,1,1536]` with `past_key_values` (fixed shape),
  instead of `concat`-growing `embeds` and re-running the full LM.

**PCC gate — green.** `test_e2e_tts` (N=6/S=5): e2e PCC **0.99990** (was 0.99983), token schedule
identical to HF, all 19 stubs invoked. Stage PCCs healthy (hidden_last 0.9967, latents 0.9990, audio
0.9876, semantic/feedback 0.9998). Log `_vibevoice_logs/e2e_kvcache.log`. PCC-neutral, as predicted.

**RTF — modest (~5%), and the per-stage breakdown explains why.** N=39/S=20: **12.36 s → 12.07 s**
(RTF **0.412× → 0.431×**; per-frame **0.325 → 0.309 s**). Per-frame device-synced micro-timing:

| stage | time | share | KV-cache effect |
|---|---|---|---|
| diffusion head ×20 (S steps) | 0.114 s | 37 % | unchanged |
| acoustic decode (vocode) | 0.084 s | 27 % | unchanged |
| semantic encode | 0.081 s | 26 % | unchanged |
| **LM decode step** | **~0.03 s** | ~10 % | **was growing w/ seq → now O(1) constant** |

The LM was only ~10–20 % of per-frame cost, so O(L²)→O(L) only buys ~5 %. But it also **stops RTF
degrading as the sequence grows** (matters for long utterances) and — the real point — makes the
decode step **fixed-shape**, so it is now traceable. **The dominant per-frame cost is the 20
sequential diffusion-head dispatches + vocode + semantic, all eager op-dispatch** (the tuner's 31 %
host-overhead). That is exactly what **trace+2CQ** removes → Step 3. Log `_vibevoice_logs/bench_kvcache.log`.

Committed as checkpoint `ef82d72a07`.

## Manual structural optimize — Step 3: trace the diffusion loop (ATTEMPTED — blocked, diagnosed)

**Plan.** The single biggest per-frame item is the diffusion head dispatched **S=20× sequentially**
(0.114 s, 37 %). Every per-step timestep + DPM coefficient is identical across frames, so the only
per-frame-varying inputs are `cond` and the initial `noise`. That makes the *whole* S-step loop an
ideal trace target: pin `cond`/`noise` to persistent buffers, capture the full loop once, then each
frame is a **single `execute_trace`** instead of 20× (head + solver) eager dispatches. Implemented
`_build_diff_trace` + a traced `_sample_latent` (with an eager `_sample_latent_core` fallback) and
opened the e2e/bench devices with a `trace_region_size`.

**Result — blocked by a hard architectural constraint.** The device **hung** (>6 min vs 70 s) with:
`Allocating device buffers is unsafe due to the existence of an active trace. These buffers may be
corrupted once a trace is executed.` Root cause: the real AR `run()` **interleaves** the persistent
diffusion trace with (a) the **growing KV-cache** (`ttnn.concat` allocates a bigger K/V every step)
and (b) per-frame **eager allocations** for vocode / semantic / connectors / LM-decode. Holding a
trace *active* across all of that corrupts it and deadlocks the device.

The proven trace pattern in the codebase (`xtts_v2`/vibevoice `Pipeline.run_selftest`) is
**capture → execute → `release_trace`** on **fully-resident** buffers *in isolation* — never a
persistent trace held across a long run that keeps allocating. So trace-in-the-real-run is not a
drop-in; it needs the run to become **allocation-stable** first.

**Reverted** the trace attempt to keep the tree at the validated `ef82d72a07` checkpoint (eager
diffusion, KV-cache). No regression.

**Concrete path forward (scoped, larger).** To land trace in the real run:
1. **Fixed-capacity KV-cache** — pre-allocate `[1, kv_heads, C, head_dim]` per layer and *write* the
   new K/V at the running position (slice-assign) instead of `concat`-growing. Removes the per-step
   allocation churn and makes the decode step allocation-stable.
2. **Resident vocode / semantic / connectors** — fixed-shape, pre-allocated I/O buffers, reused each
   frame (no per-frame `from_torch`/allocation), so the eager high-water mark stops moving.
3. **Trace each fixed-shape stage** (diffusion loop, vocode, semantic, decode) with copy-in/execute/
   copy-out, keeping every buffer resident — mirroring the working `Pipeline` self-test but wired
   into `run()`. Optionally add the CQ1 (2CQ) input-staging that `Pipeline` already scaffolds.
This is the remaining lever for the 31 % host-dispatch idle and is where the real-time headroom is;
it is a substantial, PCC-gated refactor rather than an incremental edit.

## Manual structural optimize — Step 4: the full trace-enablement refactor (in progress)

Went ahead with the full refactor. Building it as PCC-gated milestones, checkpointing each green.

### Milestone A — fixed-capacity KV-cache (DONE, PCC green)
Replaced the growing `concat` KV-cache (which allocated a bigger K/V every step → blocks trace)
with **pre-allocated per-layer `[1, kv_heads, C, head_dim]` buffers written IN PLACE**: `fill_cache`
seeds the prompt at prefill, `update_cache` writes each decode token at `cache_pos`, and the decode
step attends over the **full capacity C** with an additive mask that blocks the not-yet-written
positions (fixed shape, trace-ready). Probed the ops first (`_kv_probe.py`): `fill_cache` preserves
f32 exactly; `update_cache` re-tilizes the containing 32-row tile in **bf16** (standard for KV, and
PCC-safe here). Added as a third opt-in mode in `qwen2_decoder_layer`/`qwen2_model` (defaults still
reproduce the isolated harness byte-for-byte). `run()` allocates the buffers once (C = tile-aligned
≥ prompt+N+8) and threads `kv_buffers`/`cache_pos`.

**PCC gate — green.** `test_e2e_tts` (N=6/S=5): e2e PCC **0.99988** (vs 0.99990 for the concat
cache — negligible, from the decode-K/V bf16), token schedule matches HF, all 19 stubs invoked.
Log `_vibevoice_logs/e2e_fixedkv.log`. The LM decode step is now fixed-shape AND allocation-stable.

### Real-output re-verification (post-KV-cache)
Regenerated a listenable clip on the current committed code to confirm the pipeline still produces
real speech after the KV-cache work: `demo_tts --frames 39 --ddpm-steps 20` →
**124 800 samples = 5.20 s @ 24 kHz** at `/tmp/vibevoice_tt_fixedkv.wav`. Real audio, produced by
the 19 native TTNN stubs. (e2e runs also gate the TT waveform vs the HF golden at PCC ≈ 0.9999.)

### The trace blocker — root cause and the fix that unblocks it
Two earlier attempts to wrap a persistent trace around the per-frame loop **hung** with
"Allocating device buffers is unsafe due to the existence of an active trace." Root cause: a trace
cannot coexist with ANY eager device allocation in the replay loop. Fixed-capacity KV removed the
KV growth, but the vocode/semantic/connector/argmax ops still allocated per frame → still hung.

**The unlock (validated in isolation, `_trace_cache_probe.py`):** a captured trace *can* accumulate
the KV-cache in place across `execute_trace` replays if the write position is a **staged one-hot
buffer** rather than a Python int / baked index:

    cache = cache*(1 - onehot) + k_new*onehot     # pure elementwise, f32
    ttnn.copy(new, cache_buf)                      # in-place update of the persistent buffer
    # per step: copy_host_to_device the staged k_new + onehot, then execute_trace (NO device alloc)

Probe result — writing 3 tokens at rows 0/1/2 via replay: `err = 0.000e+00` on every written row,
rows ≥ 3 stay zero, **no hang**. This is f32-exact and needs only basic elementwise ops — it avoids
the sharded decode stack (`paged_update_cache` requires the `nlp_create_qkv_heads_decode` height-
sharded layout; probed and rejected as too invasive for the graduated stubs). The same staging
pattern carries the per-step RoPE `cos/sin` and the attention mask into resident buffers.

### The landing plan (PCC-gated milestones)
* **Phase 1** ✅ fixed-capacity KV-cache (above).
* **Phase 2** (in progress) traceable LM decode: q/k/v proj + staged-RoPE + one-hot masked-add cache
  write + masked attention over C + FFN, all in ONE trace; validate LM-decode PCC vs eager.
* **Phase 3** resident + traced post-LM chain (diffusion → vocode → semantic → connectors).
* **Phase 4** allocation-free audio accumulation (write each frame into a fixed waveform buffer).
* **Phase 5** assemble the zero-alloc resident per-frame loop into `run()`; e2e PCC gate + RTF.
* **Phase 6** 2CQ input staging on CQ1 overlapping CQ0 compute; final RTF + commit.

### Phase 2 — traceable LM decode (DONE, PCC green)
Added a `write_onehot` decode mode to `qwen2_decoder_layer` (one surgical change; every other op
verbatim, defaults untouched → isolated harness unaffected): in decode it swaps `update_cache`
(which bakes the seq index → not traceable) for the validated **f32 masked-add** write
(`cache = cache*(1-onehot) + k*onehot`, then in-place `copy`). The write position is the staged
`write_onehot` tensor, so ONE captured trace is valid at every decode position.

Validated in isolation (`_vibevoice_logs/_trace_decode_probe.py`): capture the full 28-layer decode
step ONCE, then replay it for 4 successive positions feeding the changing RoPE/mask/one-hot/embed
through **resident buffers only** (`copy_host_to_device` + `execute_trace`, no device alloc in the
loop). Result vs the committed eager `update_cache` decode:

    step 0 (pos 32): PCC=0.999960   step 2 (pos 34): PCC=0.999933
    step 1 (pos 33): PCC=0.999930   step 3 (pos 35): PCC=0.999929   -> PHASE2_TRACE_DECODE PASS

No hang. This is the same replay-with-in-place-cache pattern that hung twice before — it now works
because the loop does zero device allocation. The LM decode (the token-serial part of the frame)
is trace-ready.

### Phase 3 — traceable post-LM chain (DONE, PCC green)
Target: capture the WHOLE post-LM per-frame compute as one trace —
`cond,noise -> [S-step diffusion loop] -> latent -> vocode(decoder) -> semantic(encoder) ->
acoustic/semantic connectors -> feedback`. First capture attempt hit a real `TT_FATAL`
("Writes are not supported during trace capture") at `s_conv1d.py`: the conv stubs build their
causal padding by calling `ttnn.zeros(...)` INSIDE `forward`, and `ttnn.zeros` host-writes to
zero-fill — illegal mid-capture.

Fix (numerics-neutral): a shared `_stubs/_trace_pad.py::cached_zeros(cache, shape, ...)` that
creates each constant zero-pad block ONCE (on the eager warm-up call, before capture) and reuses
the resident tensor thereafter. Routed the five post-LM-path stubs that pad in `forward` through
it: `s_conv1d`, `convlayer`, `norm_conv_transpose1d` (decoder), `tokenizer_encoder` strided conv
(semantic), `timestep_embedder` (diffusion head). The value is always zero → PCC unchanged; the
only effect is `forward` is host-op-free after warm-up so the padded conv captures into a trace.

**PCC gate — green** (`_vibevoice_logs/_trace_post_probe.py`): the full chain captured ONCE and
replayed for 3 distinct (cond,noise) pairs via resident cond/noise buffers (host->device stage +
`execute_trace`, no device alloc): PCC feedback = **1.000000**, audio = **1.000000** every rep,
no hang. Both trace-heavy halves of the per-frame step (LM decode + post-LM compute) are now
proven trace-ready.

### Phase 4 + 5 — full traced generation loop (DONE, PCC green)
Assembled the whole per-frame loop as TWO replayed traces with zero steady-state device allocation
(`_vibevoice_logs/_trace_e2e_probe.py`):
* **setup (eager, once):** prefill the KV-cache; warm-up (compile) the two step graphs; re-prefill
  to reset state; capture `trace_post` and `trace_lm`.
* **Phase 4 audio accumulation:** each frame's `[1,1,3200]` chunk is masked-added into a fixed
  `[1,1,N,3200]` waveform buffer at a staged frame one-hot (same in-place trick as the KV write) —
  no `concat`-growing list, no per-frame allocation.
* **per frame (replay):** read the 4 valid-token logits to host → constrained argmax (records the
  token, guards the diffusion fast path); stage the changing inputs (noise, RoPE cos/sin, decode
  mask, KV one-hot, waveform one-hot) via host->device copies; `execute_trace(post)` (writes
  feedback→next-decode-input + waveform[f]); `execute_trace(lm)` (feedback → next hidden + logits +
  in-place KV). The LM output buffer IS the post chain's `cond` and the post `feedback` IS the LM's
  next input — so no extra copies.

**PCC gate — green** (N=6/S=5): traced token schedule == eager; **PCC(traced,eager)=0.999890**,
**PCC(traced,HF)=0.999877**. The entire generation loop is now traced and numerically faithful.

### Final RTF — traced vs eager (the payoff)
`_vibevoice_logs/_bench_rtf.py`, N=39 frames / S=20 DDPM steps (5.20 s of 24 kHz audio), on-device,
best-of-3 after warm-up, both modes timing prefill + the full per-frame generation loop:

    eager   : 7507.8 ms total |  192.5 ms/frame | RTF 1.444
    traced  : 4525.2 ms total |  116.0 ms/frame | RTF 0.870   (one-time trace capture 931 ms)
    speedup : 1.66x

**Trace+KV-cache takes VibeVoice-1.5B from RTF 1.44 (slower than real time) to RTF 0.87 (faster
than real time) on a single p150 Blackhole** — 5.20 s of speech generated in 4.53 s. The win comes
from eliminating the per-op host dispatch across the ~28-layer decode + diffusion/vocode/semantic
chain every frame (host-bound → single `execute_trace` dispatch per segment). PCC is preserved
end-to-end (0.9999 vs eager and vs HF). Remaining headroom: Phase 6 (2CQ input staging) and folding
the traced path into `pipeline.run()` as the default when a trace region is available.

### Phase 6 — trace+2CQ folded into `pipeline.run()` (the customer path) + CORRECTED RTF
The prototype numbers above (`_bench_rtf.py`, RTF 0.87 / 1.66×) were measured on a **forced 39-frame
traced loop while the eager reference stopped early on a token** — an apples-to-oranges frame count.
The productionized path fixes both the measurement and the plumbing:

- **Folded into the real entry point.** `VibeVoiceTTS.run()` gained an opt-in `use_trace`/`two_cq`
  path (eager fallback preserved). The single LM instance is reused via a new host-free traced-decode
  branch in the `qwen2_model` stub (`write_onehot` masked-add KV write) — no weight duplication.
  `demo_tts` and the e2e test open the device with `trace_region_size` + `num_command_queues=2` and
  run this same path, so demo == test == customer.
- **2CQ.** Per-frame inputs (noise, RoPE cos/sin, decode mask, KV one-hot, waveform one-hot) are
  precomputed once, then staged on **CQ1 with events overlapping CQ0 compute** (frame f+1 staged
  while frame f computes). Contribution is small — the staging is a few KB — so the headline win is
  trace (host-dispatch removal), not the CQ1 overlap.
- **Gated.** New `test_e2e_tts_traced` passes: **19/19 stubs native, e2e PCC 0.99989** vs HF.
- **Corrected RTF** (`_bench_final.py`, N=39 / S=20, 5.20 s audio, `bench_force_diffusion=True` so
  BOTH paths run exactly 39 real diffusion frames — comparable):

      eager      : 11538.1 ms | 295.8 ms/frame | RTF 2.219
      traced+2CQ :  5547.8 ms | 142.3 ms/frame | RTF 1.067
      speedup    : 2.08x

  **Honest read:** at S=20 the traced+2CQ path is **RTF ≈ 1.07** — essentially at the real-time line,
  marginally over (~0.35 s over budget on 5 s). Real-time (RTF < 1) is reached at **S ≲ 15** or by
  Tracy-guided diffusion-head op tuning. The frame budget is fixed at **133.3 ms** (3200 samples @
  24 kHz); per-frame cost is dominated by the diffusion head × S.

**Still open (2 red on the completion checklist):** (a) Tracy-validate the RTF (current numbers are
wall-clock best-of-3), and (b) manual Tracy op-level analysis of the traced path's highest-cost
modules — expected to point at the diffusion head, the lever to push S=20 under RTF 1.0.

## Tier-1 optimize — bf16 diffusion-head pass (DONE, PCC-gated, crosses real-time)

The diffusion speech head is dispatched **S=20× per frame** (the largest per-frame item) and every
matmul in it is a tall-skinny `[1,K]×[K,M]` matvec — i.e. **memory-bound on reading the weight
matrix**. Storing those weights in a narrower dtype cuts the weight DRAM traffic ~2× (bf16) / ~4×
(bfp8), which is the highest-leverage precision lever on this path.

Implemented as a centralized, env-gated helper (`_stubs/_precision.py`, `VIBEVOICE_DIFF_PREC =
fp32|bf16|bfp8`) wired into the 5 head stubs (`vibe_voice_diffusion_head`, `head_layer`,
`feed_forward_network`, `final_layer`, `timestep_embedder`). Default **fp32** keeps the isolated
per-component PCC harnesses byte-for-byte unchanged; `VibeVoiceTTS(diff_prec=...)` opts the
customer pipeline into bf16 by default. Precision-sensitive ops (RoPE/timestep freqs outer-product,
adaLN shift/scale/gate, the eps output) are cast back to f32; only the heavy matvecs go low.

**Precision sweep (traced+2CQ, N=39/S=20, 5.20 s audio):**

| mode | e2e PCC | per-frame | RTF | vs eager |
|---|---|---|---|---|
| fp32 (prev) | 0.99985 | 135.1 ms | 1.013 | 2.01× |
| **bf16 (chosen)** | **0.99958** | **128.3 ms** | **0.962** | **2.19×** |
| bfp8 | 0.98713 | 127.9 ms | 0.959 | 2.21× |

**bf16 is the sweet spot:** it crosses **RTF < 1.0 (0.962, faster than real-time)** with essentially
no accuracy loss, whereas bfp8's extra ~0.006 RTF isn't worth dropping PCC to 0.987. bfp8 barely
beating bf16 confirms the head matmuls are only a *slice* of the frame — the remaining fp32 cost is
the vocoder convs (~27%) + semantic encoder (~26%) + LM decode, which this pass did NOT touch.

**Both gates green on the new bf16 default:** `test_e2e_tts` e2e PCC 0.99981, `test_e2e_tts_traced`
e2e PCC 0.99958, 19/19 stubs. Logs: `_vibevoice_logs/{bf16_gate,bf16_bench,bfp8_run,default_bf16_verify}.log`.

### Extending bf16 — LM (kept) and tokenizer/vocoder (rejected)
Extended the same helper to the other matmul-heavy stages, PCC-gated stage by stage (traced+2CQ, N=39/S=20):

| stage added | RTF | per-frame | e2e PCC | audio-stage PCC | kept? |
|---|---|---|---|---|---|
| head only | 0.962 | 128.3 ms | 0.99958 | 0.971 | ✅ |
| + LM (q/k/v/o + SwiGLU; scores stay fp32) | **0.935** | 124.7 ms | 0.99932 | ~0.97 | ✅ |
| + tokenizer matmuls (norm_conv1d/‑transpose1d, f_f_n) | 0.932 | 124.3 ms | 0.99960 | **0.9576** | ❌ reverted |

**LM bf16 kept** — a clean +2.8% RTF (0.962→0.935) at negligible PCC cost; only the projection/MLP
weights go bf16 (the softmax-sensitive attention *score* matmuls stay fp32). **Tokenizer/vocoder bf16
rejected** — it bought only ~0.4% RTF (the conv stubs are datamove/layout-churn bound, not matmul-bound)
while dropping the per-chunk **audio-stage PCC from ~0.97 to 0.958**; a bad trade for a quality-sensitive
TTS model, so the vocoder/semantic path stays fp32. Logs: `_vibevoice_logs/{bf16_batch1_lm,bf16_batch2_full}.log`.

**Landed bf16 = diffusion head + LM, RTF 0.935 (2.28× eager), e2e PCC 0.99932.** Remaining headroom is
structural (the vocoder's datamove/layout-churn), not precision — a target for Tracy-guided op work.

## Structural optimize — channels-last `Block1D` (kill the vocoder layout-churn) (DONE, PCC-gated)

The vocoder (acoustic decoder) + semantic encoder are **~44% of per-frame cost** and, unlike the head,
are **datamove/layout-bound, not matmul-bound** (which is why bf16 did nothing for them). Per-stub
micro-timing (`_vibevoice_logs/_prof_stages.py`) showed the tell: every `block1_d` call cost **~2 ms
regardless of T** — T=1 cost 2.26 ms, T=3200 cost 2.11 ms. That fixed cost is op overhead + tensor
transposes, not compute.

**Root cause:** `Block1D` carried its state channels-first `[B,C,T]`, but *every* sub-op inside it —
the two RMSNorms (normalize over C), the depthwise mixer taps (`[1,1,C]` broadcast), the `gamma`/
`ffn_gamma` scales, and the FFN — naturally wants **channels-last `[B,T,C]`**. So the block was doing
~10 `transpose(1,2)` per block (transpose→transpose-back identity pairs), each a device datamove, plus
the mixer transposed in/out again on top.

**Fix (`block1_d.py` + `convlayer.py`):** run the whole block channels-last — **one** transpose in,
**one** transpose out. `convlayer` now exposes a transpose-free channels-last core (`forward_tc`,
`[B,T,C]→[B,T,C]`) that `Block1D` calls directly; its channels-first `forward` is unchanged so the
isolated `convlayer` PCC harness stays byte-identical. Cuts ~8 transposes/block × 26 vocoder blocks
(+ the semantic encoder's blocks). Numerically exact (removed ops are identity transpose pairs).

**Result (traced+2CQ, N=39/S=20, 5.20 s audio):**

| | vocoder | semantic | RTF | per-frame | e2e PCC |
|---|---|---|---|---|---|
| before (bf16 head+LM) | 63.5 ms | 61.7 ms | 0.935 | 124.7 ms | 0.99932 |
| **channels-last Block1D** | **57.6 ms** | **56.4 ms** | **0.907** | **121.0 ms** | **0.99932** |

**+3% RTF (0.935→0.907, 2.24× eager) at zero PCC cost.** Both isolated harnesses (`test_convlayer`,
`test_block1_d`) and the `test_e2e_tts_traced` gate (19/19 stubs, PCC 0.99932) stay green. Logs:
`_vibevoice_logs/{prof_stages,prof_stages2,bench_final2,e2e_traced_gate3}.log`.

## Diffusion-step (S) sweep — evaluated, NOT reduced (quality-first)

The diffusion head runs S× per frame and scales ~linearly in S, so fewer steps is the obvious remaining
RTF lever. Swept S ∈ {20,15,12,10,8,6} on the traced+2CQ path (`_vibevoice_logs/_sampler_sweep.py`),
measuring RTF (matched N=39) and a log-STFT distance of the audio vs the S=20 anchor:

| S | RTF | log-STFT dist vs S20 |
|---|---|---|
| **20 (kept)** | **0.907–0.915** | 0.000 (anchor) |
| 15 | 0.844 | 0.110 |
| 12 | 0.809 | 0.120 |
| 10 | 0.787 | 0.154 |
| 8 | 0.750 | 0.100 |
| 6 | 0.724 | 0.137 |

**Decision: keep S=20.** The quality metric **jumps on the very first cut** (S20→15 = 0.11) then plateaus —
i.e. steps are **quality-limited, not a free win** (the diffusion latent feeds back into the LM, so each S
is a different trajectory; note natural frame counts swung 24–39). RTF also shows **diminishing returns**
past S≈10 (0.787→0.724 from 10→6). For a quality-sensitive TTS deliverable the ~0.12 RTF we could claw
back isn't worth the audible cost, so **S=20 stays the default** (customer demo now defaults to S=20 / 64-frame
horizon). The step knob remains available (`--ddpm-steps`) for latency-over-quality use cases.

**Landed, quality-neutral: RTF 0.907 at full S=20 quality, e2e PCC 0.99932.**
