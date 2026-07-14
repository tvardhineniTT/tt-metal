# Bring-up plan: `Qwen/Qwen2-VL-7B-Instruct`

Backend template: **Qwen2-VL (native VLM)** at `models/demos/qwen2_vl/demo` (canonical HF id: `Qwen/Qwen2-VL-7B-Instruct`).
New `model_type` = `qwen2_vl`; sibling `model_type` = `qwen2_vl`.

**Summary:** 6 REUSE · 7 NEW component(s).

## Components

| Status | Component | Sibling tt-file (reuse target) | HF reference (for NEW) |
|---|---|---|---|
| **NEW** | `qwen2_v_l_text_model` | `—` | `transformers/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py` |
| **NEW** | `qwen2_v_l_decoder_layer` | `—` | `transformers/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py` |
| **NEW** | `qwen2_vision_transformer_pretrained_model` | `—` | `transformers/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py` |
| **NEW** | `qwen2_v_l_vision_block` | `—` | `transformers/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py` |
| **REUSE** | `qwen2_m_l_p` | `models/tt_transformers/tt/mlp.py` | `—` |
| **REUSE** | `qwen2_v_l_attention` | `models/tt_transformers/tt/attention.py` | `—` |
| **NEW** | `vision_mlp` | `—` | `transformers/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py` |
| **REUSE** | `vision_attention` | `models/tt_transformers/tt/attention.py` | `—` |
| **REUSE** | `qwen2_v_l_r_m_s_norm` | `models/common/rmsnorm.py` | `—` |
| **NEW** | `patch_merger` | `—` | `transformers/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py` |
| **NEW** | `patch_embed` | `—` | `transformers/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py` |
| **REUSE** | `qwen2_v_l_rotary_embedding` | `models/tt_transformers/tt/rope.py` | `—` |
| **REUSE** | `vision_rotary_embedding` | `models/tt_transformers/tt/rope.py` | `—` |

## Shared modules (always reusable, no copy needed)

| Purpose | tt-metal path |
|---|---|
| LayerNorm / RMSNorm | `models/common/rmsnorm.py` |
| LightweightModule base | `models/common/lightweightmodule.py` |
| Tensor helpers | `models/common/tensor_utils.py` |
| Generic utility funcs | `models/common/utility_functions.py` |

## Action by status

- **REUSE**: import / call the sibling's tt-module unchanged. Weight names match. The global PCC gate enforces this — if it fails, `force_adapt_all` demotes the REUSE component to NEW and the brain iterates per-component.
- **NEW**: write/adapt the TTNN port. A stub file is generated under `_stubs/` (torch fallback by default), then progressively rewritten to native ttnn through per-component PCC iteration. If a sibling tt-file with the same role exists, the agent reuses its layout and updates shape constants (hidden_size, num_heads, intermediate_size, eps); otherwise it writes from scratch against the HF reference.

## Per-component shape diff

### `qwen2_v_l_text_model` — NEW
_module-tree: occ=1 leaves=283 sample_paths=['language_model']_

| field | new model | sibling |
|---|---|---|

### `qwen2_v_l_decoder_layer` — NEW
_module-tree: occ=28 leaves=280 sample_paths=['language_model.layers.0', 'language_model.layers.1']_

| field | new model | sibling |
|---|---|---|

### `qwen2_vision_transformer_pretrained_model` — NEW
_module-tree: occ=1 leaves=230 sample_paths=['visual']_

| field | new model | sibling |
|---|---|---|

### `qwen2_v_l_vision_block` — NEW
_module-tree: occ=32 leaves=224 sample_paths=['visual.blocks.0', 'visual.blocks.1']_

| field | new model | sibling |
|---|---|---|

### `qwen2_m_l_p` — REUSE
_reuse_registry: swiglu_mlp -> models/tt_transformers/tt/mlp.py::MLP (REUSE). derived from compatibility.py BUILDING_BLOCKS 'SwiGLU MLP'. hidden_act dispatched via activation_map; supports silu/gelu/relu/quick_gelu/gelu_pytorch_tanh. | module-tree: occ=28 leaves=112 sample_paths=['language_model.layers.0.mlp', 'language_model.layers.1.mlp']_

| field | new model | sibling |
|---|---|---|

### `qwen2_v_l_attention` — REUSE
_reuse_registry: gqa_attention -> models/tt_transformers/tt/attention.py::Attention (REUSE). derived from compatibility.py BUILDING_BLOCKS 'GQA attention'. Requires num_attention_heads % num_key_value_heads == 0. | module-tree: occ=28 leaves=112 sample_paths=['language_model.layers.0.self_attn', 'language_model.layers.1.self_attn']_

| field | new model | sibling |
|---|---|---|

### `vision_mlp` — NEW
_module-tree: occ=32 leaves=96 sample_paths=['visual.blocks.0.mlp', 'visual.blocks.1.mlp']_

| field | new model | sibling |
|---|---|---|

### `vision_attention` — REUSE
_reuse_registry: gqa_attention -> models/tt_transformers/tt/attention.py::Attention (REUSE). derived from compatibility.py BUILDING_BLOCKS 'GQA attention'. Requires num_attention_heads % num_key_value_heads == 0. | module-tree: occ=32 leaves=64 sample_paths=['visual.blocks.0.attn', 'visual.blocks.1.attn']_

| field | new model | sibling |
|---|---|---|

### `qwen2_v_l_r_m_s_norm` — REUSE
_reuse_registry: rmsnorm_text -> models/common/rmsnorm.py::RMSNorm (REUSE). derived from compatibility.py BUILDING_BLOCKS 'RMSNorm (text)'. ttnn.rms_norm requires TILE layout; distributed RMSNorm handles multi-chip. | module-tree: occ=57 leaves=57 sample_paths=['language_model.layers.0.input_layernorm', 'language_model.layers.0.post_attention_layernorm']_

| field | new model | sibling |
|---|---|---|

### `patch_merger` — NEW
_module-tree: occ=1 leaves=4 sample_paths=['visual.merger']_

| field | new model | sibling |
|---|---|---|

### `patch_embed` — NEW
_module-tree: occ=1 leaves=1 sample_paths=['visual.patch_embed']_

| field | new model | sibling |
|---|---|---|

### `qwen2_v_l_rotary_embedding` — REUSE
_reuse_registry: standard_rope -> models/tt_transformers/tt/rope.py::RotaryEmbedding (REUSE). derived from compatibility.py BUILDING_BLOCKS 'Standard RoPE'. | module-tree: occ=1 leaves=1 sample_paths=['language_model.rotary_emb']_

| field | new model | sibling |
|---|---|---|

### `vision_rotary_embedding` — REUSE
_reuse_registry: standard_rope -> models/tt_transformers/tt/rope.py::RotaryEmbedding (REUSE). derived from compatibility.py BUILDING_BLOCKS 'Standard RoPE'. | module-tree: occ=1 leaves=1 sample_paths=['visual.rotary_pos_emb']_

| field | new model | sibling |
|---|---|---|

## Bring-up checklist

1. For each **REUSE** row above, import the sibling tt-module directly in the scaffolded demo's `tt/` instead of editing the cloned copy. The global PCC gate enforces correctness — if it fails, the brain auto-promotes REUSE to NEW via `force_adapt_all`.
2. For each **NEW** row, open the matching file under `_stubs/` and replace the `NotImplementedError` (or torch fallback) with a TTNN port driven by the linked HF reference. If a sibling tt-file with the same role exists, reuse its layout and update shape constants.
4. Once every component passes its PCC test, run `python -m scripts.tt_hw_planner prepare $MODEL --execute` to confirm the assembled model runs end-to-end.
