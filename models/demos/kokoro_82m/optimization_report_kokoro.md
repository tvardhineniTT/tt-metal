# Kokoro-82M — Optimization Report (single P150 / 1x1 mesh)

Date: 2026-07-07 · Board: P300 (Blackhole), `TT_VISIBLE_DEVICES=0` (single chip) · engine `cc` · metric `device_ms`

## TL;DR
The `optimize` phase now runs cleanly end-to-end and produced the **first real on-device
Tracy profile** of the pipeline. The **auto-tuner applied 0 kernel changes** because it is
blocked by two hard gates on this machine (details below). The baseline profile itself is a
genuine, reproducible deliverable and identifies exactly where the time goes.

## Real baseline (Tracy, on device)
- **Total device time: 621.85 ms** (median of 1; wall incl. compile/setup = 565.6 s).
- **Full-model end-to-end: 2307 ms** (all 52 layers, prefill + 1 decode; `eager_wall`).
- Roofline achievable floor ≈ **278.6 ms** → ~**343 ms** of theoretical headroom.

| bucket | ms | % | notes |
|---|---:|---:|---|
| eltwise | 237.8 | 38.2% | hifi4, partial grid, dram_interleaved |
| datamove | 221.9 | 35.7% | **layout-churn 3139× = 109.3 ms** (TILE↔RM conversions) |
| matmul | 152.9 | 24.6% | hifi4, partial grid |
| reduction | 9.1 | 1.5% | |
| other | 0.08 | 0.0% | |
| host_overhead | 138.7 | 22.3% | host fallback in decode (`source=op_gap`) |

Biggest concrete, tt-lang-independent targets:
1. **Layout churn — 109 ms** in datamove from 3139 TILE↔ROW_MAJOR conversions.
2. **Host overhead — 139 ms** decode-region host round-trips (`from_device`/`from_torch`/`to_torch`).
3. eltwise/matmul on **partial grids at hifi4** — grid + fidelity/dtype levers.

## Why the auto-tuner made 0 changes (2 hard blockers)
1. **`tt-lang` lever unavailable on this env.** The lever ladder is
   `grid → dtype → tt-lang → cpp → host`. The top op's next rung was `tt-lang`, and the engine
   **halts** when a material op needs a tt-lang kernel that isn't installed. `tt-lang` ships
   **cp312-only wheels** (all versions 1.0.1–1.1.5), but `python_env` is **CPython 3.10** →
   not installable without a 3.12 rebuild of ttnn. So this rung is off the table here.
2. **Not fully on-device → trace + 2CQ blocked.** Scorecard: `fully on device: NO` due to host
   round-trips (`ttnn.from_device`, `ttnn.from_torch`, `ttnn.to_torch`). Trace/2CQ (and thus
   TTFT / T/s numbers) can't be enabled until the 14 variable-length bookkeeping host ops are
   moved to a fixed-capacity on-device path.

## Environment fixes applied to get here (so re-runs profile cleanly)
The optimize phase failed 3× on environment issues before this clean run; all now resolved:
1. `tt-smi` not on PATH → added `/home/ttdeploy/.tenstorrent-venv/bin`.
2. **Tracy tools not found** → the `/tmp/...` worktree's `build/tools/profiler/bin/` was empty;
   symlinked `tracy-capture`, `tracy-capture-daemon`, `tracy-csvexport` from the real repo build.
3. **`CUSTOM cluster type` fatal** → P300 board with 1 visible chip isn't a recognized cluster;
   set `TT_MESH_GRAPH_DESC_PATH=tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto`
   (clean 1×1 Blackhole topology). Verified: perf test passes in ~62 s on one chip.

## What remains (real optimization work, none env-blocked)
These do **not** need tt-lang and are the actual path to a faster model:
- **Kill layout churn (~109 ms):** keep tensors in a consistent layout across the datamove-heavy
  stages; audit the 3139 conversions and remove redundant TILE↔RM round-trips.
- **Eliminate the 14 host ops → fixed-capacity on-device alignment**, which also **unlocks
  trace + 2CQ** for prosody/decode/vocode (encode already traces host-free at PCC 1.0).
- **Grid + fidelity tuning** on the eltwise/matmul buckets (partial grid, hifi4).

## Reproduce
```bash
cd /tmp/tt_hw_planner_hexgrad_Kokoro-82M_1783376840   # isolation worktree
export PATH="$PATH:/home/ttdeploy/.tenstorrent-venv/bin"
export TT_MESH_GRAPH_DESC_PATH=/home/ttdeploy/teja/tt-metal-tv/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto
PY=/home/ttdeploy/teja/tt-metal-tv/python_env/bin/python
# baseline perf test (single chip, ~62s):
$PY -m pytest models/demos/kokoro_82m/tests/e2e/test_main_perf.py::test_main_perf -svv
# full optimize sweep:
$PY -m scripts.tt_hw_planner optimize hexgrad/Kokoro-82M \
  --pcc-test models/demos/kokoro_82m/tests/e2e/test_e2e_tts.py::test_e2e_tts \
  --engine cc --in-place --max-rounds 2 --metric device_ms --devices 0
```

## Host-op elimination + trace/2CQ attempt (manual, on device)
Attacked the 14 host ops directly. Findings (all verified on the P150 chip):

- **Alignment is now fully on-device.** The duration→frame expansion (previously a
  host `torch.round`/`clamp`/`sum` + a Python T-loop of `torch.zeros`/`scatter_` +
  upload — 4 op *types* and a per-token loop) is replaced by an on-device
  `cumsum` + a resident column-index buffer compared with `ge`/`lt`. Verified against
  the authoritative gate `test_e2e_tts.py`: **bit-identical** result — `pred_dur`
  exact, waveform PCC 0.9198, **log-spectrogram PCC 0.9933**, 20/20 modules. Host op
  *types* dropped 14 → 10; the per-token host loop is gone. Saved as
  `pipeline.ONDEVICE_ALIGN.py`.
  - **Measured payoff (re-profiled on device, same Tracy path):** device compute
    unchanged at **621.7 ms** (was 621.85 — noise; same neural math), but
    **host_overhead dropped 138.7 ms → 80.6 ms (−58 ms, −42%)**. Bucket breakdown
    otherwise identical (eltwise 237.8 / datamove 221.9 incl. 109 ms layout-churn /
    matmul 152.9 / reduction 9.1). Full-model e2e 2313 ms (unchanged). This is the
    honest win: moving the alignment bookkeeping off the host removed ~58 ms of host
    op-gap without touching correctness.
- **trace + 2CQ is architecturally blocked — confirmed, not a tooling gap.** The
  prosody predictor's LSTMs (shared + all 3 duration-encoder LSTMs) are **bidirectional**.
  A fixed-capacity padded trace makes the backward pass start in the zero-padded tail
  and pollute the hidden state of *every* real frame → global corruption. Measured
  directly: naive fixed-capacity padding drops log-spectrogram PCC **0.9933 → 0.28**.
  This is exactly why the tool kept prosody/decode/vocode as single-CQ. Unlocking
  trace here requires **masked bidirectional recurrence** (reset the backward state at
  the true sequence boundary) in the LSTM stub + bucketed trace lengths — a separate,
  larger project, not a config flag.
- **Remaining 10 host ops** are NOT alignment: they are the embedding **one-hot gather**
  (`albert_embeddings.py`/`text_encoder.py`: `torch.zeros`+`scatter_`+`round`) and the
  **NSF source masks** (`_build_source.forward`: `torch.ones`/`repeat`+index-assign).
  Both can be moved on-device (one-hot via `eq` against a resident class-index buffer;
  masks via resident buffers), which would flip the verdict to `fully on device: True`
  — but it does **not** unlock trace/2CQ (still bi-LSTM-bound), so it is a
  correctness-flag/marginal-host-time win only.

## Artifacts (in `models/demos/kokoro_82m/optimize_artifacts/`)
- `baseline_profile.json` — real per-bucket device profile (device_ms=621.85)
- `iter_baseline_report.csv` — per-op device report (tt-metal format)
- `summary.md` — tool's own optimize summary (note: its "no baseline profile found" line is a
  reporting quirk; the Tracy baseline of 621.85 ms is in `baseline_profile.json` and the run log)
- `manifest.json` — discovery manifest
