# P2 work log: functional vision tower

All commands run on sjc-snva-tp100 (one P150a) from `/local/ttuser/gtobar/tt-metal` after
`source $PPLX_RUN/env.sh` (`PPLX_RUN=/local/ttuser/gtobar/tt-ops/runs/pplx-embed-v2-context`).
Scratch scripts and logs: `$PPLX_RUN/p2/` and `$PPLX_RUN/p2/logs/`. Date 2026-12-02.

## 1. Model facts (verified)

- `config.json` `vision_config`: depth 12, hidden 768, 12 heads (head_dim 64), intermediate 3072,
  `gelu_pytorch_tanh`, in_channels 3, patch 16, temporal_patch 2, spatial_merge 2, out_hidden 1024,
  num_position_embeddings 2304 (48x48), deepstack_visual_indexes []. LayerNorm eps 1e-6 and rotary
  theta 10000 are hard-coded in `modeling_qwen3_5.py` (transformers 5.12.1).
- Checkpoint: 154 non-text tensors; vision prefix `visual.` (`model.safetensors.index.json`).
- HF forward (`Qwen3_5VisionModel.forward`): patch embed, `pos_embed(bilinear_indices) * weights`
  summed, rotary `(position_ids[..., None] * inv_freq).flatten(1)` duplicated -> cos / sin, blocks
  with `cu_seqlens` (sdpa: per-image split), merger = LayerNorm then view(-1, 3072) then fc1, erf
  GELU, fc2 (`pooler_output`). The processor orders patches so 4 consecutive ones are one merge block.
- Image path: `PplxContextualModel.prepare_images` -> `ImageEncodingConfig.prepare` ->
  Qwen3VLProcessor (min_pixels 16384, max_pixels 1800000); asserts frames == 1.

## 2. Reference

`reference/hf_vision_reference.py`: `cached_vision_reference(model_fn, names, capture_sublayers)`.
`python $PPLX_RUN/p2/build_refs.py min_pixels dog_512 page_800x1100 cat_640x480+ocr_248x76` and
`... max_pixels` (measured): grids 8x8, 32x32, 68x50, [30x40, 4x16], 68x102 (6936 patches);
HF CPU 5.3 s (incl. model load) / 0.3 / 1.6 / 0.4 / 8.4 s, max_pixels max RSS 2.24 GB, cache file
436 MB. `probe_hf64.py`: HF fp32 vs the same tower in fp64: tower PCC 1.0000000, min token cos 1.00000
(cat, ocr, max_pixels).

## 3. Op probes (`probe_ops.py`, `probe_mm_round.py`, `probe_mm_acc.py`, `probe_typecast.py`, `probe_exp.py`, `probe_heads.py`, `probe_ln.py`, `probe_ln2.py`)

| probe | result (measured) |
|---|---|
| `ttnn.embedding` with fp32 table | TT_FATAL "Weights tensor must have BFLOAT16 dtype" -> hi + lo bf16 tables |
| column broadcast multiply [N, 768] x [N, 1] fp32 | max diff 0.0 |
| `ttnn.gelu` accurate vs erf / tanh form | 1.2e-6 / 4.7e-4; fast mode 2.3e-2; explicit tanh formula 4.5e-7 vs tanh form |
| reshape [1056, 768] -> [264, 3072] TILE | exact |
| matmul with fp32 operands, x = 1 + 0.97 * 2^-7 against identity | 1.0068359375 (A) / 1.005859375 (B): truncation toward zero |
| positive self-dot, K = 4096 | fp32 operands -1.040e-3 relative bias; bf16 operands +6.1e-5 |
| bf16-exact operands, K = 64 / 768 / 3072, HiFi4 / HiFi3, packer_l1_acc on / off | rel 3.1e-4 to 3.2e-4 in every case |
| device typecast / op output dtype fp32 -> bf16 | identical to round-to-nearest-even |
| exp, fused subtract+exp, reciprocal, rsqrt, tanh (fp32) | rel max <= 1.4e-7 |
| nlp_create_qkv_heads / nlp_concat_heads on fp32, apply_rotary fp32 | exact / exact / 3.7e-8 |
| `ttnn.layer_norm` on real residuals (max_pixels blocks 0, 5, 11 outputs) | rel 1.94e-3 / 1.89e-3 / 3.14e-3 |
| two-pass LayerNorm from `ttnn.mean` on the same | rel 7.5e-8 / 7.1e-8 / 1.4e-7 |

## 4. First implementation and first numbers (`probe_tower.py`)

All-bf16 matmul operands, fp32 residual, `ttnn.layer_norm`, matmul attention: every per-block PCC
>= 0.99996, but tower PCC at max_pixels only 0.995531 (min token cos 0.557). Chained-block run on
max_pixels: hidden PCC drifts 0.999971 (block 0) -> 0.997943 (block 11) while the merger alone on the
HF last-block output scores 0.999992: the error is accumulated drift, not one module.

## 5. Precision sweep (`probe_precision.py`, `probe_chain.py`, `probe_attn.py`, `probe_block0.py`, `probe_attn_steps.py`)

Tower PCC (logs `precision_max_pixels.log`, `precision_sweep2.log`):

| variant | max_pixels | cat_640x480 | ocr_248x76 | dog_512 |
|---|---|---|---|---|
| all bf16, ttnn LN | 0.995531 | 0.999217 | 0.999298 | 0.999650 |
| fp32 attention operands | 0.998250 | 0.999358 | 0.997990 | 0.999637 |
| fp32 activations | 0.995268 | | | |
| fp32 weights | 0.996558 | 0.998779 | 0.998497 | |
| fp32 attention + fp32 weights | 0.998571 | 0.999006 | 0.998048 | 0.999559 |
| 2-part attention + 2-part weights, ttnn LN | 0.998469 | 0.999301 | 0.998243 | 0.999735 |
| same, composite LN | 0.996718 | 0.999683 | 0.998772 | 0.999789 |
| final defaults with ttnn LN | 0.999408 | 0.999820 | 0.999940 | 0.999906 |
| final defaults (3-part qkv on fp32 norm1 output, 6-product scores, 2-part rest, composite LN) | 0.999599 | 0.999936 | 0.999961 | 0.999954 |

What explained it:
- More accurate components did not monotonically help the tower (ocr got worse with fp32
  attention). `probe_chain.py` on ocr: isolated block contributions improved at every block, but the
  chained error jumped at block 5 (where |x| grows from ~190 to ~900): block 5 amplifies its input
  error, and which variant "wins" depended on the direction of that error.
- Block 0 kept an isolated contribution error of ~3e-3 under every operand variant.
  `probe_block0.py` / `probe_attn_steps.py` (dog_512): per-head max |score| 30435, 38802, 30238,
  43592, 28706, 479027, 24781, 51868, 21869, 514, 50542, 51400; per-head attention output error up to
  9.8e-2 (head 1); qkv relative error 1e-4 even with fp32 input and 3-part operands (the 3.1e-4 matmul
  floor). The bf16 norm1 output in front of qkv was the dominant term: with an fp32 norm1 output and a
  3-part qkv projection the block-0 contribution error went 2.99e-3 -> 1.07e-3, and the tower
  numbers moved to the last row above. 3-part score operands alone changed nothing
  (attention error 2.319e-3 -> 2.317e-3); splitting the softmax weights e changed nothing either.

## 6. Tests

- `pytest tests/pcc/test_vision_inputs.py tests/pcc/test_vision_modules.py tests/pcc/test_vision_tower.py -q -s -p no:cacheprovider`
  (`t_vision_r2.log`): `41 passed in 21.94s`. Numbers in README.
- First version of the suite with the fp32-operand defaults (`t_vision_r1.log`): 32 passed in 17.34 s,
  max_pixels tower 0.998571.
- Default suite (P1 + P2) `pytest models/demos/pplx_embed_v2_context/tests/pcc -q -s -p no:cacheprovider`
  (`t_all_p2_r1.log`): see section 7.

## 7. Final runs

- Default suite, P1 + P2 (`t_all_p2_r1.log`, tmux `tt-bringup_pplx_p2_1`):
  `146 passed, 5 skipped, 2 warnings in 69.71s` (P1's 105 + 5 opt-in skips unchanged, plus 41 vision).
- Watcher (`watcher_p2.log`, tmux `tt-bringup_pplx_p2_2`): `TT_METAL_WATCHER=10
  TT_METAL_LOGS_PATH=/local/ttuser/gtobar/tt-cache/pplx_embed_v2_context/watcher_p2 pytest
  tests/pcc/test_vision_tower.py -k 'test_vision_tower and (batch2 or min_pixels or page)'`:
  `8 passed, 6 deselected in 40.04s`; `generated/watcher/watcher.log` 1617 lines, 0 matching
  `error|assert|exception|sanitize|overflow`. Covered: per-block and tower for min_pixels,
  page_800x1100 and batch2 (multi-image path), determinism. Not covered under the watcher: dog_512,
  max_pixels, audit. Under the watcher page_800x1100 tower PCC is 0.999971 vs 0.999989 without it
  (reproduced in two non-watcher runs); min_pixels and batch2 match to 6 digits. A later plain run
  after the black reformat (t_vision_r3.log, 41 passed) also gave 0.999971 for page (min token cos
  0.9934), so the difference is not caused by the watcher. It varies between processes; within one
  process the output is bit-identical. Not investigated.
