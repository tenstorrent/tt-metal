# P2: functional vision tower

Functional TTNN implementation of the vision tower of `perplexity-ai/pplx-embed-v2-context-0.6b`
(revision `6d1fddab0a18478acc0a51edd1e81333fe441095`; HF `Qwen3_5VisionModel`), validated against the
HF fp32 CPU model on real weights and real images. One Blackhole P150a, eager (no trace), functional
precision first (optimization deferred by the person).

Architecture (checkpoint `vision_config`, verified): patch embed (Conv3d 3 -> 768, kernel = stride =
(2, 16, 16), a linear map of the 1536-value patch), learned 48x48 position table bilinearly
interpolated to the image grid, 2D rotary (row / column, 16 frequencies each, rotate-half over
head_dim 64), 12 pre-norm blocks (LayerNorm eps 1e-6, 12-head attention with qkv / proj bias,
full attention inside each image and none across images, MLP 768 -> 3072 -> 768 with
gelu_pytorch_tanh), patch merger (LayerNorm, 2x2 patches -> 3072, fc1 3072 -> 3072, erf GELU,
fc2 -> 1024). `deepstack_visual_indexes` is empty. Checkpoint prefix `visual.`.

## What runs on device

| Module | File | Contract (in -> out) |
|---|---|---|
| Config, precision | `tt/vision/config.py` | `VisionConfig.from_hf` (fails on uncovered configs), `VisionPrecisionConfig`, checkpoint loaders |
| Input prep (host) | `tt/vision/inputs.py` | `pixel_values [sum n_i, 1536]`, `grid_thw [n, 3]` -> `VisionInputs` (packed pixels, bilinear corners / weights, rotary row / col, per-image segments and key-padding bias) |
| Linear (+ bias) | `tt/vision/linear.py` | `[1, 1, N, in]` -> fp32 `[1, 1, N, out]`; bf16 split-operand modes |
| Patch embed | `tt/vision/vision_model.py` `PatchEmbed` | pixels fp32 `[1, 1, N, 1536]` -> fp32 `[1, 1, N, 768]` |
| Interpolated pos embed | `tt/vision/position.py` `InterpolatedPosEmbed` | 4 x corner idx uint32 `[1, N]`, 4 x weight fp32 `[1, 1, N, 1]` -> fp32 `[1, 1, N, 768]` (device gather of bf16 hi + lo tables) |
| 2D rotary | `tt/vision/position.py` `VisionRotaryEmbedding` | row, col uint32 `[1, N]` -> cos, sin fp32 `[1, 1, N, 64]` |
| LayerNorm | `tt/vision/layer_norm.py` | fp32 `[1, 1, N, d]` -> `[1, 1, N, d]` (out dtype per caller) |
| Attention | `tt/vision/attention.py` | norm1 out `[1, 1, N, 768]` + cos / sin + `VisionInputs` -> fp32; block diagonal per image |
| MLP | `tt/vision/mlp.py` | bf16 `[1, 1, N, 768]` -> fp32 |
| Block | `tt/vision/block.py` | residual fp32 -> fp32 |
| Merger | `tt/vision/merger.py` | fp32 `[1, 1, N, 768]` -> fp32 `[1, 1, N / 4, 1024]` |
| Tower | `tt/vision/vision_model.py` `VisionModel` | `prepare_inputs` (host) -> `forward` (device) -> `to_torch` (host, per-image `[n_i / 4, 1024]`) |

Packed patch layout: images are stacked along rows, image i at rows `[offset_i, offset_i + s_pad_i)`,
`s_pad_i = round_up(n_i, 32)`. Padding rows have zero pixels, zero position weights and rotary
position 0, and are excluded as keys by a -1e9 bias row of that image; their outputs are don't-care.
Patches keep the processor's order, in which every 4 consecutive patches form one 2x2 merge block,
so the merger is a device reshape and image i's merged tokens are rows
`[offset_i / 4, offset_i / 4 + n_i / 4)`.

Host vs device boundary: image preprocessing (the model's own `PplxContextualModel.prepare_images`,
Qwen3VLProcessor, min_pixels 16384, max_pixels 1800000) and the grid-derived index tables
(bilinear corners / weights, rotary positions, segments) are host input prep, like text positions in
P1; `test_vision_index_tables_match_hf` checks them against `transformers.vision_utils`. The forward
(patch embed -> pos embed -> rotary gather -> 12 blocks -> merger) is device-only (audit below).

Images only: `t == 1` is required (the model's image path asserts frames == 1); video is not covered.

## Precision

Three measured facts drove the defaults (all in `work_log.md`):

1. Block 0 attention logits are huge: per-head max |q k^T / 8| of 2e4-5e4 in 9 of 12 heads and
   479027 in head 5 (dog_512). The softmax is then decided by score differences of a few units, so
   q and k need close to fp32 accuracy (inferred: bf16 rounding, 2^-9 relative, of a 479027 score
   is ~900). Measured: a full-precision qkv path (fp32 norm1 output, 3-part operands; 3-part score
   operands alone changed nothing, 2.319e-3 -> 2.317e-3 attention error) took the
   isolated block-0 contribution error from 3.0e-3 to 1.07e-3 and max_pixels tower PCC from 0.9970
   to 0.9996.
2. ttnn.matmul truncates float32 operands toward zero to ~10 mantissa bits (a positive self-dot comes
   out 1.04e-3 low), while device fp32 -> bf16 typecasts round to nearest even. Even bf16-exact
   operands give 3.1e-4 relative output error. Splitting an fp32 operand into 2 or 3 bf16 parts and
   summing the leading partial products removes the bias and most of the error.
3. `ttnn.layer_norm` has 1.9e-3 to 3.1e-3 relative error on these residual streams (which reach
   |x| = 32055); a two-pass LayerNorm from `ttnn.mean` has ~1e-7.

Defaults (`VisionPrecisionConfig`): residual fp32; norm1 output fp32 into a qkv projection with
3-part operands (`qkv_precision="bf16x3"`); attention scores from 3-part q / k (`bf16x6`), softmax
weights and v in 2 parts; other projections 2-part weights (`bf16x2`) on bf16 activations (patch
embed: 2-part fp32 pixels); composite LayerNorm; RoPE, softmax and the gelu in fp32 elementwise ops;
exact-softmax matmul attention (the text stack's `_attention_matmul` scheme, fp32 scores,
[v | 1] denominator).

Tower PCC by precision variant (measured, `probe_precision.py`):

| variant | max_pixels | cat_640x480 | ocr_248x76 | dog_512 |
|---|---|---|---|---|
| all bf16 operands, ttnn LayerNorm | 0.995531 | 0.999217 | 0.999298 | 0.999650 |
| fp32 attention + fp32 weights, ttnn LayerNorm | 0.998571 | 0.999006 | 0.998048 | 0.999559 |
| defaults with ttnn LayerNorm | 0.999408 | 0.999820 | 0.999940 | 0.999906 |
| defaults | 0.999599 | 0.999936 | 0.999961 | 0.999954 |

## PCC vs HF fp32 (real weights, bar 0.995)

Measured 2026-12-02, `pytest tests/pcc/test_vision_*.py -s` (log `$PPLX_RUN/p2/logs/t_vision_r2.log`,
41 passed in 21.94 s). Per-block: every block fed the HF block input, PCC of its output per image;
"contribution" = PCC of (output - input), which the residual cannot hide. Tower: pixels -> merged
1024-d tokens on device, per image. Token cos and pooled cos are informational (P3 gates pooled
embeddings).

| image set | grid (patches) | merged tokens | blocks 0-11 PCC (min) | contribution PCC (min) | tower PCC | token cos min / p1 / p50 | pooled cos |
|---|---|---|---|---|---|---|---|
| min_pixels (mnist 28x28 -> 128x128) | 8x8 (64) | 16 | 0.999999 | 0.999998 | 0.999837 | 0.9978 / 0.9981 / 0.999998 | 0.9999951 |
| dog_512 (512x512) | 32x32 (1024) | 256 | 0.999999 | 0.999998 | 0.999954 | 0.9938 / 0.9979 / 0.999993 | 0.9999996 |
| page_800x1100 (rendered text page) | 68x50 (3400) | 850 | 0.999999 | 0.999997 | 0.999971-0.999989 (*) | 0.9934-0.9995 / 0.9998 / 0.999996 | 0.9999999-1.0000000 |
| max_pixels (2048x1365 -> 1632x1088, 1.78 Mpx) | 68x102 (6936) | 1734 | 0.999998 | 0.999998 | 0.999599 | 0.8855 / 0.9918 / 0.999972 | 0.9999997 |
| batch2: cat_640x480 | 30x40 (1200) | 300 | 0.999999 | 0.999998 | 0.999936 | 0.9941 / 0.9981 / 0.999991 | 0.9999997 |
| batch2: ocr_248x76 | 4x16 (64) | 16 | 0.999999 | 0.999997 | 0.999961 | 0.9999 / 0.9999 / 0.999962 | 0.9999865 |

(*) page_800x1100 shows two values across processes: 0.999989 in two runs and 0.999971 in two others
(one under the watcher, one plain run, t_vision_r3.log). Within a process, repeat runs are bit-identical.
Every other set matches to 6 digits. Cause not investigated (guess: a per-process difference in
program config or core assignment that changes accumulation order). Until P3 the page was rendered
from this folder's README, so README edits between runs changed the image itself (inferred: a more
likely cause of the two values). Since P3 it renders frozen text (`reference/page_800x1100.txt`);
tower PCC on that page: 0.999993, token cos min 0.9998 (measured 2026-12-02, current main).

Sub-modules in isolation (`test_vision_modules.py`, dog_512 and batch2): patch embed, interpolated
position embedding and block-0 input PCC 1.000000 (pos-embed max abs 1.2e-5); rotary cos / sin max abs
3.8e-6; norm1 max abs 1.9e-6; attention blocks 0 / 11 >= 0.999996; MLP >= 0.999999; merger 0.999999.
The HF fp32 reference itself agrees with an fp64 run of the same tower to PCC 1.0000000 on
max_pixels and batch2 (`probe_hf64.py`), so the remaining tower error is the device's.

What is left: the worst max_pixels merged token (cos 0.8855) sits after 12 blocks of drift that
starts in block 0's attention (above) and grows where the massive activations appear (block 5,
|x| ~ 900, block 11 up to 32055). The per-block outputs are at 0.999998 or better.

## Determinism

`test_vision_tower_determinism`: two forwards on the same inputs give bit-identical merged tokens
(`torch.equal`, max diff 0.0) on page_800x1100 and batch2.

## Fallback audit

1. Runtime (`test_vision_tower_fallback_audit`, batch2, the multi-image path with per-image slices
   and the padded-key bias): `VisionModel.forward` under a `TorchFunctionMode` recorder with
   `ttnn.from_torch`, `ttnn.to_torch`, `ttnn.as_tensor`, `ttnn.Tensor.cpu`, `ttnn.Tensor.to_torch`
   wrapped by counters: 0 torch calls, 0 host conversions; PCC re-checked after.
2. Static (`test_vision_static_scan`): AST scan of `tt/vision/*.py` for `torch.`, `from_torch`,
   `to_torch`, `.cpu(`, `as_tensor`. Only setup and host boundary functions match: constructors
   (`from_state_dict`, `from_weight`, `load_device_weights`, `load_vision_state_dict`), table builders
   (`rotary_tables`, `split_hi_lo`, `_table`), host input prep / readback (`build_vision_inputs`,
   `bilinear_indices_and_weights`, `rotary_positions`, `plan_segments`, `up_idx`, `up_tile`,
   `prepare_inputs`, `to_torch`, `pack_patches`, `unpack_patches`, `unpack_merged`). No forward.
   Shared text helpers used inside the forward (`tt/rope.apply_rotary`, `tt/chunking.concat_many`)
   are device-only (P1 scan).

## DRAM and time

Peak allocated DRAM sampled at every `ttnn.deallocate` during one forward (lower bound; op-internal
temporaries not sampled), weights included: min_pixels 0.498 GiB (~ the weights: about 0.5 GB with
split weight parts and the [v | 1] blocks, inferred), dog_512 0.686, page_800x1100 2.420, batch2
0.775, max_pixels 7.669 GiB of 31.83 GiB. The max_pixels peak is the attention score block:
12 heads x 6944 x 6944 fp32 = 2.31 GB is over the 2 GiB `attn_score_budget_bytes`, so it runs in two
query blocks, each holding scores, exp and the split parts. Forward wall time (eager, includes
first-run compiles of a new shape): 0.33 s at dog_512, 3.06 s at max_pixels.

## Commands

```bash
source /local/ttuser/gtobar/tt-ops/runs/pplx-embed-v2-context/env.sh
pytest models/demos/pplx_embed_v2_context/tests/pcc/test_vision_inputs.py \
       models/demos/pplx_embed_v2_context/tests/pcc/test_vision_modules.py \
       models/demos/pplx_embed_v2_context/tests/pcc/test_vision_tower.py -q -s   # 41 passed, ~22 s warm
pytest models/demos/pplx_embed_v2_context/tests/pcc -q                          # whole default suite
```

HF vision references are cached in the same directory as the text references (`PPLX_REF_CACHE_DIR`,
default `<checkout>/../tt-cache/pplx_embed_v2_context/reference`, files `vision_<hash>.pt`), keyed by
`vision_reference_code_hash()` (HF revision, transformers / torch versions, the test-image table, the
processor bounds and the source of the image builders and runner), the image names, each image's
pixel fingerprint and the captured sub-layers. A cold cache costs about 10 s of CPU for max_pixels
(436 MB file) and under 2 s for each other set, so every set stays in the default run; nothing is
opt-in.

## Limits

- Still images only (`t == 1`); a video grid raises.
- Largest image: `max_patches_per_image` (default 7040 = round_up(1800000 / 256, 32), the processor's
  max_pixels bound); larger grids raise in `prepare_inputs`. The rotary table covers grid sides up to
  2048 patches (`max_side`). Both are constructor arguments.
- Tested batch: 2 images in one call. The attention is a host loop over images (device ops only),
  so many small images cost one dispatch group each.
- Precision costs speed: the split-operand matmuls run 2 to 6 matmuls per projection and 6 score
  matmuls per attention block; performance work is deferred.
- Not run: watcher (see work_log), trace, perf report.
