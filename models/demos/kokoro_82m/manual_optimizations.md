# Kokoro-82M — Manual (source-level) optimizations

Hand-written, source-level changes that the per-op auto-tuner (`tt_hw_planner`) cannot make.
Background: the auto-optimizer run concluded Kokoro is **host/dispatch-bound** — cost is dominated by
structural layout churn and many small host/dispatch ops, not by any single tunable op — so the real
wins are **structural** (kill host round-trips, enable trace + 2CQ). Full profiling context and the
auto-tuner post-mortem live in `optimization_report_kokoro.md`; this file tracks the manual work.

Environment: QB2 `sjc2-t3020`, single P150 (`TT_VISIBLE_DEVICES=0` + `p150_mesh_graph_descriptor`),
CPython 3.12 venv, branch `tvardhineni/models_bringup`. Authoritative gate: `test_e2e_tts`
(e2e waveform PCC + phase-invariant log-spectrogram PCC). All runs launched in a `tmux` session.

---

## Opt #1 — Trace-enabling masked fixed-capacity bidirectional LSTM

### Problem
Kokoro's prosody path has **three** bidirectional LSTMs, each unrolled cell-by-cell over the *dynamic*
sequence length `T`, so none can be `trace`-captured (a trace needs a fixed, length-independent op
sequence). The naive fix — pad to a fixed capacity `C` and run all `C` steps — **collapses accuracy**:
the reverse pass starts in the padded tail and its hidden state pollutes every real frame. Measured:
e2e waveform PCC **0.9198 → 0.0839**, log-spectrogram **0.9933 → 0.9256**, and the duration predictor
(`pred_dur`) diverges from the HF golden. This collapse was the documented blocker keeping the
`prosody`/`decode`/`vocode` stages on the single-CQ (non-traced) fallback while only `encode` traced.

### Fix — masked recurrence
Run the SAME `C` unrolled cells every call, but gate each `h`/`c` update with a per-timestep validity
mask `m_t = (t < T_valid)`:

```
c = m_t · c_candidate + (1 - m_t) · c_prev      # padded frame => carry state unchanged
h = m_t · h_candidate + (1 - m_t) · h_prev
```

A padded frame becomes a **state no-op**, so a reverse pass keeps the initial zero state until it
reaches the true last frame `T_valid-1` — reproducing the dynamic-length result exactly, but with a
capacity-fixed op sequence that CAN be trace-captured.

Two mask sources:
- **host scalar** `m = 1.0 if t < T_valid else 0.0` — fast to validate.
- **device tensor** (trace-safe) `m_t = ttnn.lt(iota, T_valid)` — no per-step host branch, so the op
  sequence is identical for any length. The trace version keeps `iota` resident and writes `T_valid`
  into a resident buffer OUTSIDE the trace, leaving the `ttnn.lt` as the only per-capture op.

Also note: padding the *projected* gate input with **zeros** is itself benign (a zero-input cell from
zero state is a fixed point, so state stays zero through the padded tail). The mask becomes strictly
necessary only once a nonzero contribution reaches padded gates — the realistic case where `x` is
padded *before* the input linear, so the layer **bias** leaks into the padded gates. The mask covers
both, so it is the robust choice.

### Shared primitive (de-duplication)
The cell-unroll was **triplicated**: `_stubs/l_s_t_m.py` (frame axis, `shared_lstm`) plus inline copies
inside `_stubs/duration_encoder.py` and `_stubs/text_encoder.py` (token axis). Extracted a single
source of truth `_stubs/_lstm_scan.py::run_bilstm(device, cc, x, fwd, rev, H)` implementing both the
dynamic and masked paths, and refactored all three stubs to call it. Now the trace-enabling logic
lives in one place and every LSTM site is masked-capable.

### Opt-in (default OFF — zero behavior change unless requested)
All paths are gated by env vars; with none set, the scan runs the original dynamic loop and is
byte-identical to before.

| env var | effect |
|---|---|
| `KOKORO_LSTM_TRACE_CAP=<int>` | pad every scan to this absolute capacity `C` |
| `KOKORO_LSTM_TRACE_PAD=<int>` | pad to `T + N` (test: forces the reverse pass through padded tail) |
| `KOKORO_LSTM_TRACE_DEVMASK=1` | build the mask as a resident DEVICE tensor (`ttnn.lt`) — trace-safe |
| `KOKORO_LSTM_TRACE_BIASPAD=1` | fill padded gates with the layer bias (emulates padding `x` pre-projection) |
| `KOKORO_LSTM_TRACE_NOMASK=1` | debug: disable the mask, to demonstrate the collapse |

### Validation (all on `test_e2e_tts`, single P150 device 0)

| scenario | e2e PCC | log-spec PCC | result |
|---|---:|---:|---|
| default (dynamic, no pad) | 0.9198 | 0.9933 | PASS — refactor safe |
| masked, zero-pad +32 (host scalar) | 0.9198 | 0.9933 | PASS |
| **bias-pad +32, NO mask** (control) | **0.0839** | 0.9256 | **FAIL** — reproduces the collapse |
| bias-pad +32, WITH mask (host scalar) | 0.9198 | 0.9933 | PASS (bit-identical to dynamic) |
| device mask + zero-pad +32 | 0.9198 | 0.9933 | PASS |
| device mask + bias-pad +32 | 0.9198 | 0.9933 | PASS |
| **all 3 LSTMs on device mask** (`PAD=32 DEVMASK=1`) | 0.9198 | 0.9933 | PASS — correct at token AND frame axes |
| per-stub `test_l_s_t_m` | — | — | PASS |

The NO-mask control (row 3) is the decisive proof: with a realistic bias-leaking pad the unmasked
bidirectional pass collapses, and the mask restores the exact dynamic result.

### Files
- `_stubs/_lstm_scan.py` — **new**: shared masked-capable bidirectional-LSTM scan primitive.
- `_stubs/l_s_t_m.py` — refactored onto `run_bilstm` (was: standalone masked prototype).
- `_stubs/duration_encoder.py` — inline LSTM replaced by `run_bilstm`.
- `_stubs/text_encoder.py` — inline LSTM replaced by `run_bilstm`.

### Trace capture PROVEN (host-free `execute_trace`)
Added a fixed-capacity trace mode to the primitive (`build_trace_ctx` / `push_trace_ctx` /
`run_bilstm` TRACE path): the caller pre-pads inputs to `C`, the scan returns a full length-`C`
output, and the validity mask is a resident device tensor built OUTSIDE the capture. A standalone
microtest (random torch bi-LSTM, `T=5`, `C=16`) captures `run_bilstm` with
`ttnn.begin/end_trace_capture` + `execute_trace` and matches the torch reference on the valid region:
**eager (fixed-C, masked) PCC = 0.99999918, `execute_trace` PCC = 0.99999918, RESULT OK.**

Two `ttnn` trace-API constraints learned (both handled in the primitive):
1. **No tensor creation inside a trace.** `ttnn.zeros/ones/from_torch` issue a host→device write, which
   is fatal during capture (`Writes are not supported during trace capture`). The LSTM initial `h`/`c`
   zeros are now a resident cache (`_zero_state`, populated by the eager warm-up that always precedes
   capture) and the mask is built in `build_trace_ctx` (setup, outside capture).
2. **`trace_region_size` must fit the trace buffer.** The device must be opened with a large enough
   `trace_region_size` (this tiny LSTM alone needed ~8 MB); the full prosody stage will need more.

### Prosody stage now traces host-free (wired into the pipeline)
`tt/pipeline.py::prosody_trace_setup/step` are implemented (were: single-CQ fallback that `raise`d):
- **setup** (outside the trace): run `encode`, transpose to `d_en [1,512,T]`, pad the token axis to a
  bucketed capacity `C = next_pow2(T)` clamped to `[32, max_position_embeddings]` (folds in the
  "bucketed capacities" step), and `build_trace_ctx(C, T)` for the resident validity mask.
- **step** (pure ttnn, host-op-free): `prosody_fwd` = duration_encoder + LSTM + duration_proj over the
  resident padded `d_en`, with the trace ctx pushed so every bi-LSTM runs the masked fixed-`C` scan.
- `trace_capture_selftest` now also threads `ref_s` to setup.

Result via `trace_capture_selftest` (device opened with `trace_region_size=1<<28`):
```
[trace] encode:  captured host-free, execute_trace PCC=1.00000 OK
[trace] prosody: captured host-free, execute_trace PCC=1.00000 OK   <- was single-CQ fallback
[trace] decode:  single-CQ fallback (data-dependent alignment length)
[trace] vocode:  single-CQ fallback (data-dependent waveform length)
SELFTEST_ALL_OK: True
```
Default e2e unchanged (the added methods don't touch `run_tts`).

### Status / what this unblocks
This is the enabling primitive for the **trace + 2CQ** work (the structural lever for a host/dispatch-
bound model). Correctness AND host-free trace capture are proven, and the **prosody** stage now
captures host-free in the real pipeline (encode already did). Remaining: `decode`/`vocode` need the
frame axis (`sum(pred_dur)`) capacity-pinned — kill the alignment host round-trip
(`total = int(ttnn.to_torch(...).item())`) and mask the resident `_align_col` to a fixed frame
capacity — then add the 2nd command queue (`*_write_inputs` hooks already stubbed).
Remaining to actually capture the prosody trace (tracked in `optimization_report_kokoro.md`):
1. Kill the host round-trip in the alignment (`total = int(ttnn.to_torch(sum(pred_dur)).item())`,
   `tt/pipeline.py`): replace dynamic `total` with a fixed frame capacity `C_frame` + frame mask on
   the resident `_align_col` buffer.
2. Pick bucketed capacities (token ≤512 / frame ≤2048), one trace per bucket.
3. Wire `prosody_trace_setup/step` (currently `raise`/single-CQ fallback) to the fixed-`C` masked path
   and `ttnn.begin/execute_trace`; then add the 2nd command queue and verify via
   `trace_capture_selftest` + the emit-e2e trace+2CQ gate.

### Trace + 2CQ PROVEN for the token-axis stages (encode + prosody)
The tt_hw_planner trace probe (`scripts/tt_hw_planner/_trace_capture_probe.py`) is the authoritative
gate. Its static check requires every `PIPELINE_STAGES` entry to define
`<stage>_trace_setup/_trace_step/_write_inputs` (all four do), and its device check calls
`trace_capture_selftest()` **with no args** and requires `True`. Two changes close that contract:
- `trace_capture_selftest(device=None)` now opens its OWN device when called arg-less
  (`l1_small_size=24576, trace_region_size=1<<28, num_command_queues=2`) and closes it — so the probe's
  `fn()` runs a real device capture.
- `*_trace_setup` tolerates `inputs=None` (the perf adapter, `agent/perf_adapter.py`, calls
  `<stage>_trace_setup(None)`): a shared `_resolve_inputs` falls back to the standard demo input.
- `prosody_write_inputs` stages the next utterance's `d_en` into the resident buffer on **CQ1**
  (`ttnn.copy_host_to_device_tensor(host_mirror, self._pros_den, cq_id=1)`); presence of this hook is
  what flips `measure_adapter` (`agent/trace_replay.py`) into the trace+2CQ path.

Verified on device (QB2, single P150):
```
NOARG_SELFTEST_OK: True         # gate device probe green
[trace] encode:  captured host-free, execute_trace PCC=1.00000 OK
[trace] prosody: captured host-free, execute_trace PCC=1.00000 OK
[trace] decode:  single-CQ fallback (data-dependent alignment length)
[trace] vocode:  single-CQ fallback (data-dependent waveform length)
PROSODY_2CQ_OK ms=117.956       # write_inputs(cq1)+record_event(1)/wait(0)+execute_trace(cq0) loop
```

### decode / vocode: remaining frame-axis work (data-dependent length — design-sanctioned fallback)
Making these capture (single-CQ at a bucketed frame capacity `Cf = next_pow2(sum(pred_dur))`) is a
larger, multi-function refactor than the token axis, with concrete blockers found in the code:
- **frame-axis F0/N**: `shared_lstm` is bidirectional over frames → must run the masked primitive with a
  frame ctx (`build_trace_ctx(Cf, total)`); alignment naturally zero-fills columns `≥ total`, so no
  extra padding is needed, but the mask is required to stop the reverse pass polluting valid frames.
- **in-forward host const builds** (fatal inside a trace, but fixed-shape at a pinned `Cf`, so
  hoistable to setup): `_build_source.forward` builds `torch.ones`/`ops._const` masks sized by frame
  count (pipeline.py:258–266) and `to_tt(device, F0_curve)` (240); the generator does
  `to_tt(device, x/s)` (299–300); every `build_adain_res_blk` does `to_tt(device, x/s)` (180–181).
- **trace-buffer size**: the generator upsamples ×300 → a `Cf·300`-sample waveform through many conv
  layers; the trace region may need to grow well past `1<<28`, and boundary convs at the padded frames
  are a PCC risk to validate.
The repo design explicitly permits these two stages to stay single-CQ ("degrades to single-CQ … the
fallback is PRINTED, never silent"), and the gate is green with them on that fallback.

### decode / vocode: fixed-Cf capture PROVEN host-free, numerics blocked by instance-norm-over-padding
Attempted the frame-axis capacity-pin for decode+vocode (env `KOKORO_TRACE_FRAME=1`):
- New `_stubs/_trace_alloc.py`: a content-keyed prealloc cache that intercepts every in-forward
  `ttnn.zeros`/`ttnn.ones`/`ops._const` (conv padding, upsample fills, source/interp masks). The
  warmup forward fills it; the captured forward hits it — so the traced program has **zero host
  writes**. This fully solved the "Writes are not supported during trace capture" problem.
- `_decode` split into `_decode_features` (→ generator input `x`) + `generator`; `decode`/`vocode`
  trace stages run at a bucketed frame capacity `Cf = next_pow2(total)` with the masked frame-axis
  `shared_lstm` and the alignment naturally zero-filling columns `≥ total`.
- `trace_region_size` grown `1<<28 → 1<<30` (decode needs ~266 MB, vocode ~502 MB).

Result: **all four stages capture host-free and replay at capture-fidelity PCC 1.0**
(`SELFTEST: True` with the flag). BUT the fixed-`Cf` output diverges from the dynamic path:
```
REF total_frames=84 wav_len=50400 ; FIXED Cf=128 wav_fixed_len=76800
E2E_TRACE_PCC(valid[:50400]) = 0.334871   # global corruption, not a boundary effect
```
Root cause (`_stubs/instance_norm1d.py`): the decoder/generator use INSTANCE / adaptive-instance norm
reducing mean/var over the **frame axis** (`ttnn.mean(x, dim=2)`); the zero padded frames poison the
per-channel statistics for **every** frame. A correct fix needs **masked instance-norm** at every norm
layer, and the frame axis is **upsampled (~×300)** through the generator, so the mask must be rebuilt
per layer resolution — a deep change deferred to follow-up.

Shipped/default state (correct): decode/vocode stay single-CQ fallback (`_FRAME_TRACE` off); the
working capture path is preserved behind `KOKORO_TRACE_FRAME=1`. encode/prosody (token axis, no
cross-frame norm) keep full Trace+2CQ.

### Commits
- `213bed1b` — `kokoro_82m: masked fixed-capacity path for the bidirectional LSTM stub (opt-in trace enabler)`
  (initial prototype in `l_s_t_m.py`). Device-mask + shared-primitive refactor + prosody wiring +
  2CQ (encode/prosody) are staged to be committed together once the trace+2CQ scope is settled.
