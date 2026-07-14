# Bring-up run report — `Qwen/Qwen2-VL-7B-Instruct`

_Generated: 2026-07-13 20:41:24 UTC_

## Outcome

**Converged** after ? iteration(s).
- Run ended: bring-up complete — gate can_stop (all components graduated or fell back)

## Backend & template match

- **Backend picked:** `Qwen2-VL (native VLM)`  (EXACT (model_type match))
- **Closest template:** `models/demos/qwen2_vl/demo`
- **Target model_type:** `qwen2_vl`
- **Sibling / template base:** `Qwen/Qwen2-VL-7B-Instruct` (model_type=`qwen2_vl`)

## Placement summary

- **ON_DEVICE** (7): graduated, native ttnn, PCC verified
  - `patch_embed`, `patch_merger`, `qwen2_v_l_decoder_layer`, `qwen2_v_l_text_model`, `qwen2_v_l_vision_block`, `qwen2_vision_transformer_pretrained_model`, `vision_mlp`
- **KERNEL_MISSING** (0): on CPU temporarily — TTNN op gap
- **PENDING** (0): retry next run

## Module placement (all components)

| module | on device? | why | per-module pytest |
|---|---|---|---|
| `patch_embed` | ✅ yes | graduated — native ttnn, PCC-verified | `models/demos/qwen2_vl/qwen2_vl_7b_instruct/tests/pcc/test_patch_embed.py::test_patch_embed` |
| `patch_merger` | ✅ yes | graduated — native ttnn, PCC-verified | `models/demos/qwen2_vl/qwen2_vl_7b_instruct/tests/pcc/test_patch_merger.py::test_patch_merger` |
| `qwen2_v_l_decoder_layer` | ✅ yes | graduated — native ttnn, PCC-verified | `models/demos/qwen2_vl/qwen2_vl_7b_instruct/tests/pcc/test_qwen2_v_l_decoder_layer.py::test_qwen2_v_l_decoder_layer` |
| `qwen2_v_l_text_model` | ✅ yes | graduated — native ttnn, PCC-verified | `models/demos/qwen2_vl/qwen2_vl_7b_instruct/tests/pcc/test_qwen2_v_l_text_model.py::test_qwen2_v_l_text_model` |
| `qwen2_v_l_vision_block` | ✅ yes | graduated — native ttnn, PCC-verified | `models/demos/qwen2_vl/qwen2_vl_7b_instruct/tests/pcc/test_qwen2_v_l_vision_block.py::test_qwen2_v_l_vision_block` |
| `qwen2_vision_transformer_pretrained_model` | ✅ yes | graduated — native ttnn, PCC-verified | `models/demos/qwen2_vl/qwen2_vl_7b_instruct/tests/pcc/test_qwen2_vision_transformer_pretrained_model.py::test_qwen2_vision_transformer_pretrained_model` |
| `vision_mlp` | ✅ yes | graduated — native ttnn, PCC-verified | `models/demos/qwen2_vl/qwen2_vl_7b_instruct/tests/pcc/test_vision_mlp.py::test_vision_mlp` |

## Reproduce

Run from the repo root. Per-component PCC (on device):
```bash
python -m pytest models/demos/qwen2_vl/qwen2_vl_7b_instruct/tests/pcc/test_patch_embed.py::test_patch_embed -svv
python -m pytest models/demos/qwen2_vl/qwen2_vl_7b_instruct/tests/pcc/test_patch_merger.py::test_patch_merger -svv
python -m pytest models/demos/qwen2_vl/qwen2_vl_7b_instruct/tests/pcc/test_qwen2_v_l_decoder_layer.py::test_qwen2_v_l_decoder_layer -svv
python -m pytest models/demos/qwen2_vl/qwen2_vl_7b_instruct/tests/pcc/test_qwen2_v_l_text_model.py::test_qwen2_v_l_text_model -svv
python -m pytest models/demos/qwen2_vl/qwen2_vl_7b_instruct/tests/pcc/test_qwen2_v_l_vision_block.py::test_qwen2_v_l_vision_block -svv
python -m pytest models/demos/qwen2_vl/qwen2_vl_7b_instruct/tests/pcc/test_qwen2_vision_transformer_pretrained_model.py::test_qwen2_vision_transformer_pretrained_model -svv
python -m pytest models/demos/qwen2_vl/qwen2_vl_7b_instruct/tests/pcc/test_vision_mlp.py::test_vision_mlp -svv
```

End-to-end / demo:
```bash
python -m pytest models/demos/qwen2_vl/qwen2_vl_7b_instruct/demo/demo.py::test_demo -svv
```

## Next steps

- **All components graduated** — wire the end-to-end pipeline:
  - `python -m scripts.tt_hw_planner emit-e2e Qwen/Qwen2-VL-7B-Instruct`
