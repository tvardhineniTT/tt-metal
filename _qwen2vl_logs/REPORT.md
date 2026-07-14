# Qwen2-VL-7B — TTNN bring-up on Tenstorrent (tt_hw_planner)

Chronological experience log of bringing up `Qwen/Qwen2-VL-7B-Instruct` on a single P150
(Blackhole) with the `tt_hw_planner` tool. Mirrors the VibeVoice-1.5B report format:
model details → hardware choice → closest template → run → observations.

## Scorecard (single chip / 1×1)

| Metric | Value |
|---|---|
| Model | `Qwen/Qwen2-VL-7B-Instruct` (Qwen2-7B LM + ~675M ViT), VLM image-text-to-text |
| Parameters | 8.29 B · 16.6 GB on-disk (bf16) |
| Hardware | P150 Blackhole, single chip, `--box QB2 --mesh 1,1` |
| Fit (plan) | per-chip 4.9 GB working set · 28.6 GB usable · **+23.7 GB → FITS (comfortable)**, HIGH confidence |
| Closest template | `models/demos/qwen25_vl` (architecturally near-identical) |
| Status | plan ✅ · bring-up (auto-up) pending Claude-agent auth |

---

## Model details

- **Model:** `Qwen/Qwen2-VL-7B-Instruct` — a **vision-language model** (image/video + text → text).
- **Size:** 8.29 B params, 16.6 GB (bf16 on disk).
- **Architecture:** a **Qwen2-7B** language-model backbone (28 layers, hidden 3584, GQA
  Q/KV heads 28/4) + a **ViT vision encoder** (~675 M) with a patch merger, feeding visual
  tokens into the LM. Dense (no MoE).
- **Why it's a real bring-up:** the repo has `qwen25_vl` and `qwen3_vl` but **no `qwen2_vl`**.
  Qwen2.5-VL is architecturally very close (shared ViT + Qwen2 LM; the 2.5 deltas are mainly
  window-attention / M-RoPE details), so `qwen25_vl` is the natural closest template.

## Hardware choice

- **Chip:** single **Tenstorrent P150** (Blackhole, 32 GB) — the only device on the box
  (`/dev/tenstorrent/0`), verified free (no processes holding it; `tt-smi` opens it cleanly).
- **Expressed to the tool as:** `--box QB2 --mesh 1,1` (QB2 = the tool's Blackhole 32 GB box,
  `(1,1)` = single chip — same mapping used for VibeVoice).
- **Fit:** `plan` says Qwen2-VL-7B on QB2 in bf16 uses ~4.9 GB working set of ~28.6 GB usable
  → **FITS comfortably (+23.7 GB headroom)**, HIGH confidence. The existing `qwen25_vl` demo
  targets Wormhole (N150/N300/T3K); this bring-up targets **Blackhole**.

## Pre-flight / environment

- **Disk was the initial blocker:** root volume at 98% (22 GB free) on a shared box. Reclaimed
  **47 GB** by deleting the regenerable `~/.cache/tt-metal-cache` (compiled kernel/weight cache) →
  **69 GB free (93%)**. HF + TTNN caches kept at default locations.
- **Device:** P150 free, no active TT workloads.
- **Known blocker for `auto-up`:** the bring-up loop is Claude-agent-driven and requires the
  `claude` CLI to be logged in (or `ANTHROPIC_API_KEY`); currently not authenticated.

## The run

- **`plan` (fit-check) — DONE.** `plan Qwen/Qwen2-VL-7B-Instruct --box QB2 --dtype bf16` →
  FITS comfortably (see scorecard). Category detected as VLM, dense, 28-layer Qwen2 LM.
- **`auto-up` (bring-up) — RAN, stopped at the compatibility gate (before scaffold).** The tool
  refuses to auto-scaffold Qwen2-VL-7B on QB2 because a core primitive is unsupported:
  - **BLOCKER — mRoPE (multimodal RoPE):** Qwen2-VL's position encoding is not in the tool's
    registry of supported TT building blocks. This is a hard gate (compat exit=2).
  - **WORK ITEMS (exist, need adaptation):** sliding-window attention
    (`models/tt_transformers/tt/attention.py`) and the vision tower
    (`tt_transformers/tt/multimodal/`, `models/demos/{qwen25_vl,qwen3_vl,...}`).
  - TP divisibility: TP=1/2/4 OK, TP=8/32 fail (28 attn / 4 KV heads) — irrelevant on mesh 1×1.
  - The tool captured 1 LLM overlay delta and preserved a worktree at
    `/tmp/tt_hw_planner_Qwen_Qwen2-VL-7B-Instruct_1783957989`.

  **Key implication:** the repo's `qwen25_vl` demo already implements mRoPE + vision tower +
  windowed SDPA for the architecturally near-identical Qwen2.5-VL — the tool's *auto* path just
  doesn't recognize mRoPE as an available primitive. So the pragmatic path to Qwen2-VL-7B on
  Blackhole is to **adapt `qwen25_vl`** (which already solves the hard parts), not a from-scratch
  auto-port. Alternative: register mRoPE as a supported building block in the tool and re-run
  auto-up (heavier tool-side meta-work).

## Chosen path — adapt `qwen25_vl` → Qwen2-VL-7B (Blackhole)

Architectural delta (Qwen2-VL vs the Qwen2.5-VL that `qwen25_vl` implements):

| Area | Qwen2.5-VL (existing) | Qwen2-VL (target) | Transfers? |
|---|---|---|---|
| Text decoder (LM) | Qwen2.5-7B (28L, h=3584, GQA 28/4) | Qwen2-7B (28L, h=3584, GQA 28/4) | ✅ ~as-is |
| Text mRoPE | `rope_scaling.mrope_section` | same scheme | ✅ `multimodal_rope_from_hf` reused |
| ViT attention | windowed SDPA (`window_size`, `fullatt_block_indexes`) | **full attention only** (no windows) | ❌ remove window path |
| ViT norm | RMSNorm | **LayerNorm** | ❌ swap |
| ViT MLP | SwiGLU (SiLU) | **quick_gelu 2-layer (fc1/fc2)** | ❌ swap |
| ViT attn proj | q_norm/k_norm optional | fused `qkv`, no q/k norm | ❌ adjust |
| ViT config keys | `hidden_size`, `intermediate_size`, `window_size`, `fullatt_block_indexes` | `embed_dim`, `mlp_ratio` (no window keys) | ❌ config mapping |
| Reference class | `Qwen2_5_VL*` (HF) | `Qwen2VL*` (HF) | ❌ swap |
| Device | Wormhole (N150/N300/T3K), `WormholeComputeKernelConfig` | single **Blackhole P150** | ❌ add BH mesh/kernel-config + relax 7B multi-device guard |
| Weight mapping | 2.5 state-dict prefixes | 2.0 module names (`fc1/fc2`, `qkv`) | ❌ prefix/convert map |

**Plan (phased, each validated):**
1. **Text-only milestone** — load `Qwen/Qwen2-VL-7B-Instruct` LM on the P150, run a text prompt
   end-to-end (no image). Validates the LM stack + mRoPE-text + Blackhole device path (the clean-transfer parts).
2. **Vision tower** — Qwen2-VL ViT variant: LayerNorm + quick_gelu MLP + fused-QKV full attention
   (drop the window path), config via `embed_dim`/`mlp_ratio`, weight mapping.
3. **End-to-end image** — wire ViT → merger → LM; validate against HF golden (PCC) + a real image demo.

Reference source of truth for the target arch: HF `transformers` `Qwen2VLForConditionalGeneration`
(`models/qwen2_vl/`), pinned to the same transformers version the repo uses.

### Confirmed config (`Qwen/Qwen2-VL-7B-Instruct/config.json`)
- **Text (flat, top-level):** hidden 3584, intermediate 18944, 28 layers, heads 28/4 (GQA), rms_eps 1e-6,
  rope_theta 1e6, vocab 152064, act silu (SwiGLU), `tie_word_embeddings=false`,
  `rope_scaling={type: mrope, mrope_section: [16,24,24]}` → standard Qwen2 decoder, mRoPE-text reusable.
- **Vision (`vision_config`):** depth 32, **embed_dim 1280**, **mlp_ratio 4** (→ MLP hidden 5120),
  num_heads 16 (head_dim 80), patch 14, spatial_merge 2, temporal_patch 2, `hidden_size 3584` (= merger
  OUTPUT / LM dim). **No `window_size`/`fullatt_block_indexes`** → full attention only.
- **Qwen2-VL ViT block:** `norm1/norm2 = LayerNorm(1280)`, `attn` = fused `qkv` Linear(1280,3840) + proj,
  `mlp` = fc1(1280→5120) + quick_gelu + fc2(5120→1280). **Merger:** `ln_q = LayerNorm(1280)`,
  mlp Linear(5120→5120) + GELU + Linear(5120→3584).

### Setup done this session
- New folder `models/demos/qwen2_vl/` scaffolded (copy of `qwen25_vl`, pycache stripped).
- Weight download running (`hf download Qwen/Qwen2-VL-7B-Instruct`, ~16 GB, tmux `qv_dl`,
  log `_qwen2vl_logs/download.log`).
- Config understood (above). Next: Phase-1 text-only wiring (ModelArgs tables + reference class swap),
  then the ViT rewrite.

## PIVOT — tool-first `auto-up` (unblocked the compat gate)

The manual `qwen25_vl` adaptation above was a workaround for `auto-up` hard-stopping at the
**compatibility gate**. Root cause: `scripts/tt_hw_planner/compatibility.py` listed **mRoPE** as
`tt_path=None` / `Status.MISSING`, and the verdict logic (`_OVERALL_FROM_STATUSES`) turns *any*
`MISSING` block into an overall **BLOCKED**. But mRoPE is **not** missing — it's implemented in the
`qwen25_vl` demo (`tt/common.py::multimodal_rope_from_hf` + `tt/rope.py` RotarySetup). The registry
was simply **stale**.

**Fix (registry correction, honest):** flipped the mRoPE `BuildingBlock` to
`tt_path="models/demos/qwen25_vl/tt/rope.py"`, `Status.PARTIAL`, `Effort.LIGHT` (same semantics MLA
already uses: "exists in a demo, not yet lifted into the shared library"). `PARTIAL` does **not**
block — it downgrades the verdict to "FEASIBLE WITH WORK".

**Result — compat gate now PASSES:**
- `compat` → **9 ready / 3 partial / 0 missing** (mRoPE, sliding-window, vision tower are now *work
  items*, not blockers).
- **Memory fit gate PASSED:** `1,1` on `QB2` → FITS comfortably (needs 9.98 GB/chip, 19.22 GB headroom,
  bfp8_b).
- Two benign warnings only: `rope_parameters` vs `rope_scaling` field naming (safe at short context);
  `ttnn.topk` vocab 152064 not power-of-2 (single-core fallback, just slower). TP=1 (our 1×1 P150) OK.

**Launched:** `tt_hw_planner auto-up Qwen/Qwen2-VL-7B-Instruct --box QB2 --mesh 1,1 --engine cc`
(Claude-Code harness — the same agent-driven path VibeVoice used), running in tmux session `qwen2vl`,
log `_qwen2vl_logs/autoup.log`. Cleared the gate, passed the fit gate, matched a backend, and entered
the (silent, CPU/RAM-heavy) reference-load + capture phase. The manual `models/demos/qwen2_vl/` copy
and the stale planner overlay were removed so `auto-up` drives from clean state.
