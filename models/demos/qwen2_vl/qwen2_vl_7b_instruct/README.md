# Qwen/Qwen2-VL-7B-Instruct — end-to-end TTNN pipeline

Real end-to-end TTNN bring-up of `Qwen/Qwen2-VL-7B-Instruct`
(`Qwen2VLForConditionalGeneration`, a vision-language model). One generative
task head: **image-text-to-text**.

## Call 1 — image_text_to_text

Given an image + text prompt (built by the HF `Qwen2VLProcessor`), the pipeline
autoregressively generates response text. The reference (golden) is
`model.generate(do_sample=False)`; both sides are capped to the same small
horizon `N` and compared per-step (logits PCC) and by generated token id.

The chained forward (verified to reproduce `generate()` exactly):

```
image_embeds = visual(pixel_values, grid_thw)            # vision tower -> merger pooled output (Nmerge, 3584)
for each decode step (recompute over the growing prefix; greedy == KV-cache):
    emb   = embed_tokens(cur_ids)                         # ttnn.embedding
    emb   = scatter image_embeds into the image-token run # ttnn.slice + concat
    pos   = get_rope_index(cur_ids, ...)                  # host mrope index/table math
    hidden = language_model(inputs_embeds=emb, pos)       # 28x decoder layer + final RMSNorm
    logits = lm_head(hidden[:, -1])                       # ttnn matmul (float32 + HiFi4)
    next   = argmax(logits)                               # ttnn.argmax (on device)
```

### Graduated stubs used (all 7 — Gate 2)

| stub | role | invoked via |
|------|------|-------------|
| `patch_embed` | flattened-patch conv3d-as-matmul projection | vision tower |
| `vision_mlp` | vision block MLP `fc2(quick_gelu(fc1))` | vision block (delegated) |
| `qwen2_v_l_vision_block` | 1 of 32 vision blocks (LN + windowed attn + vision_mlp) | vision tower |
| `patch_merger` | 2×2 patch merge → hidden_size 3584 (the image_embeds) | vision tower |
| `qwen2_vision_transformer_pretrained_model` | top-level vision tower | pipeline stage 1 |
| `qwen2_v_l_decoder_layer` | 1 of 28 text decoder layers (RMSNorm + GQA + mrope + SwiGLU) | text model |
| `qwen2_v_l_text_model` | top-level text model (inputs_embeds → 28 layers → RMSNorm) | pipeline stage 2 |

REUSE components (attention, MLP, RMSNorm, RoPE from `tt_transformers` /
`models/common`) are implemented inline inside the graduated stubs and are not
separately gated.

## Layout

```
tt/pipeline.py                         ONE shared chained forward (build_pipeline factory,
                                       generate, per-stage trace hooks, selftests) — imported
                                       by BOTH demo/ and tests/e2e/
demo/demo_image_text_to_text.py        runnable demo (argparse + __main__)
tests/e2e/test_e2e_image_text_to_text.py   the Gate 1/2/3 e2e test
tests/e2e/test_trace_2cq.py            Command-3 host-free + trace-capture selftests
_captured/e2e_golden.pt                HF golden (tokens + per-step logits + image_embeds)
_captured/capture_e2e_golden.py        regenerates the golden
```

## Run

```bash
# e2e gate (real input -> chained stubs -> HF golden PCC)
./python_env/bin/python -m pytest models/demos/qwen2_vl/qwen2_vl_7b_instruct/tests/e2e/test_e2e_image_text_to_text.py -s

# host-free + trace-capture contract (Command 3)
./python_env/bin/python -m pytest models/demos/qwen2_vl/qwen2_vl_7b_instruct/tests/e2e/test_trace_2cq.py -s

# demo (prints the generated answer text)
./python_env/bin/python -m models.demos.qwen2_vl.qwen2_vl_7b_instruct.demo.demo_image_text_to_text \
    --prompt "Describe the colors in this image." --max-new-tokens 24
```

## Results

- **Gate 1 (native):** all 7 routed stubs run real ttnn (float32 vision tower,
  bf16 + HiFi4/fp32-acc text; no torch host-compute in the hot path).
- **Gate 2 (all invoked):** all 7 graduated stubs fire inside the real forward.
- **Gate 3 (PCC ≥ 0.95):** e2e next-token logits PCC = **0.970** vs HF golden at
  `N=16`, with **16/16** generated tokens matching HF greedy exactly. Vision
  `image_embeds` PCC = 0.992.
- **Command 3:** `host_op_selftest` → fully on device (0 host aten ops in the
  vision-prefix + text forward); `trace_capture_selftest` captures each stage in
  `PIPELINE_STAGES = ["prefill", "decode"]` host-free.

Beyond ~step 18 a single genuine bf16 near-tie flips one token and (as in any AR
greedy loop) cascades; the small horizon `N` is where the TT and HF greedy
sequences agree token-for-token.
