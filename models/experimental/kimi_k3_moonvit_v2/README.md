# Kimi-K3 MoonViT-V2 vision encoder

The vision path of [Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3): patch embedding (14x14 px
patches), 27 encoder blocks, the final norm, the 2x2 patch merger and the projector to the language
model's width (7168). One still image, or one video chunk of up to 4 frames, per call; no packing. For a chunk,
each frame's position embeddings get the fixed time embedding, RoPE repeats per frame, attention runs over
every frame together, and the merger averages each window over the frames (`tt/patch_merger.py`). Videos are
sampled at up to 8 frames a second, each frame resized to 16,384 patches (a quarter of an image's), fewer frames
over the 655,360-patch budget or over 640 frames, frames under 39 tokens a chunk rejected (both limits ours), and grouped in chunks of up to 4 (`tt/video_prep.py`, following SGLang's Kimi-K3
video path, which matches Moonshot's hosted API; Moonshot has released no K3 video processor).

Layout: a ring of 4 Blackhole chips along mesh axis 1 (`(1, 4)` mesh, 2 links, `FABRIC_2D_TORUS_X`);
on a LoudBox (2x4) the tests use the first row. Patches are put in window order (each 2x2 merge
window's four patches consecutive), padded to 73,728 rows and split along the ring, so the merger is a
reshape on each chip. Attention is ring attention with the padding masked; everything else is
sequence parallel. Weights are bf16 and replicated. Activations are bf16, except the encoder's residual
stream, which is fp32 (`tt/vision_block.py`). Activations are in DRAM, except in the encoder blocks: the
norm outputs, the wo and fc1 outputs and the RoPE tables for each layer's RoPE calls are in L1, and none
is allocated while a ring attention runs. All matmuls accumulate in fp32. The encoder's
linears (wqkv, wo, fc0, fc1) are HiFi3 with packer L1 accumulation, and ring attention is HiFi3 with
the approximate exp (`tt/model_config.py`); the norms, patch embed and projector are HiFi4.
The linears run `ttnn.experimental.minimal_matmul`, except patch embed, which runs `ttnn.linear`
with a 2D program config (`tt/linear.py`), with per-layer block sizes in `tt/model_config.py`. The
encoder norms, which cast the fp32 residual stream to bf16, and the final norm run
`ttnn.experimental.dit_fused_distributed_rmsnorm` without a cluster axis (`tt/rms_norm.py`).

## Structure

The TT code needs only `ttnn` and `torch` (plus numpy and Pillow in `tt/image_prep.py`) and imports
nothing from `reference/`. The reference needs `transformers`. `service/` is the one exception: it reads
the weights with `reference/checkpoint.py` (`torch` and `safetensors`) and builds each image's prompt with
`reference/kimi_k3_vision_processing.py` (`transformers`), and its constructor builds Kimi's tokenizer
from the checkpoint's `tiktoken.model` and `tokenizer_config.json` (`tiktoken`; no code from the checkpoint runs).

| Path | Contents |
|---|---|
| `reference/modeling_kimi_k3.py`, `reference/configuration_kimi_k3.py` | Copied from [moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3); the language model is removed |
| `reference/kimi_k3_vision.py` | `KimiK3VisionModel` (upstream's vision tower, then `mm_projector`) and `load_vision_config` (selects upstream's `eager` attention) |
| `reference/checkpoint.py` | Reads `vision_tower.*` and `mm_projector.*` from a Kimi-K3 HF checkpoint |
| `reference/config.json`, `LICENSE-Kimi-K3` | The K3 `vision_config` and the upstream license |
| `reference/media_utils.py`, `reference/kimi_k3_vision_processing.py`, `reference/preprocessor_config.json` | Upstream's image processor and its config; the golden for `tt/image_prep.py` |
| `tt/image_prep.py` | PIL image to `(pixel_values, grid_thws)`, matching the HF processor: `resize_image` (resize, black padding to a multiple of 28 px; uint8), then `pixels_to_patches` (normalize, patchify; float32). `image_to_patches` runs both. `resize_array` is `resize_image` for a uint8 array, skipping PIL when no resize is needed |
| `tt/video_prep.py` | A video's plan to its segments: `plan_video` (frames sampled at up to 8 a second, the per-frame resize, the 655,360-patch budget), `plan_segments` (the sampled frames in fours, each a `KimiK3VideoSegment` with its source frame indices, resized size and start time), `segment_frames` (a segment's decoded frames, each resized as `resize_array` resizes an image, at 16,384 patches, into one grid) and `format_timestamp` (a segment's start time, `hh:mm:ss.fff`). Follows SGLang's Kimi-K3 video path |
| `tt/host_prep.py` | Device inputs built on the host: patch rows, position embeddings, RoPE cos/sin, window order, padding to `max_patches` rows. The readable form, checked against the reference |
| `tt/host_fill.py` | The same inputs, bit for bit, built fast and only for the image's rows: patches from uint8 pixels through a table of the 256 normalized values, the position table interpolated as a batch of channel chunks, RoPE tables as sums of per-axis tables |
| `tt/model_config.py` | `MoonViTConfig`, the grid check, `VisionParallel`, the compute kernel config |
| `tt/module.py` | `Module`, `ModuleList`, `Parameter`, state-dict loading, `save`/`load`, `load_cached` |
| `tt/linear.py`, `tt/rms_norm.py` | The leaf layers |
| `tt/ccl.py` | `ParallelFactor` and `TT_CCL` (links, topology, ring-attention semaphores and buffers), and the ring's fabric config, fabric packet size and link count |
| `tt/device_input.py` | `DeviceInput`: a per-image input allocated once and rewritten in place, so a trace can replay it. Its host side is a staging buffer in the device's byte layout that a host tensor borrows; a write fills only the new rows, clears the rows the last write left, and copies with no ttnn conversion |
| `tt/patch_embed.py`, `rope.py`, `vision_attention.py`, `vision_mlp.py`, `vision_block.py` | One TT module per encoder part |
| `tt/patch_merger.py`, `tt/projector.py` | `TT_Patch_Merger` (no weights) and `TT_Projector` |
| `tt/vision_model.py` | `TT_MoonViT_Vision_Tower` (patch embed, encoder, merger) and `TT_MoonViT_Vision_Model` (tower, projector). `prepare_inputs` / `prepare_image` write an image's inputs; the position embeddings, RoPE tables and `logical_n` only when the grid changes. `read_output` reads only the chips with real rows |
| `tt/trace.py` | `Trace`: captures one forward and replays it |
| `service/media.py` | `KimiK3Media`, the module the encoder service loads: `prepare_image` (the decoded PIL image in its own mode, `resize_image`) and `prepare` (a uint8 RGB array, `resize_array`: the item holds uint8 pixels, and `encode` makes the patches, straight into the device inputs), `expansion` (the image's prompt as HF's processor writes it, `<\|media_begin\|>image WxH<\|media_content\|>`, `n_tokens` = h*w/4 `<\|media_pad\|>`, `<\|media_end\|>`; W and H are the size before the resize; tokenized with Kimi's tokenizer, which the constructor loads once per process from a local checkpoint folder, its `weights_path` argument or else `$KIMI_K3_HF_MODEL`, and never downloads), `stored_nbytes`, and `load` / `encode` / `close`, which run the model on the ring through two traces, the encoder's (patch embed through the final norm, one for every grid) and the merge-and-project ones (merger and projector, one per frame count t, reading the encoder trace's output), and copy each chip's rows straight into the slot. A video is served a segment at a time: `plan_video(info)` takes the `models/common/video_info.py:VideoInfo` the service measured (frame count, average rate, displayed size) and returns the segments, whose `frame_indices` the service decodes, `prepare_video_segment(frames, segment)` converts and resizes one segment's decoded `av.VideoFrame`s into an item (`K3VideoItem`), `expansion(segment)` is the segment's start time and pads, with `<\|media_begin\|>video WxH<\|media_content\|>` before the first segment's and `<\|media_end\|>` after the last's, and `encode` writes each segment's rows into a stored value of its own under a `video` header. The frontend's slot for a video is `<\|media_content\|>` and for an image `<\|media_pad\|>` (`placeholder_token_ids`); the rows sit on `<\|media_pad\|>` for both (`embedding_token_ids`). The option `stub_embeddings` writes seeded rows with no chip |
| `service/format.py` | The stored value: a 16-byte `Header` with the media kind, then `n_tokens` x 7168 bf16 rows |
| `tests/` | Shared helpers (`common.py`, `conftest.py`), CPU tests, one device test file per part, the full-size tests, and `goldens.py` (their saved reference outputs) |

For a rolling deployment, update the Kimi prefill readers before enabling video on the encoder/frontend:
an image-only reader rejects a `video` header. Switch the runner's `PREFILL_MEDIA_MAX_REFS` and the engine's
`max_media_refs` together: they determine the H2D metadata layout even for text requests. The value 160 in
`kimi_k3_1_media.json` is for SP=4 and four 2,560-token chunks per forward (231 refs fit its 10,240-byte page).
Recompute the limit for another shape: one such chunk per forward has a 2,560-byte page and holds only 57 refs.

## Torch and ttnn

Each TT module's children use the reference's names, so it loads the reference's `state_dict()`
directly with `load_torch_state_dict`. `load_cached` caches the loaded weights as `.tensorbin` files.

```python
ccl = TT_CCL(mesh_device, num_links=2, topology=ttnn.Topology.Ring)
tt_model = TT_MoonViT_Vision_Model(config, mesh_device=mesh_device, sequence_parallel=ParallelFactor(4, 1), ccl=ccl)
tt_model.load_torch_state_dict(reference.state_dict())
pixel_values, grid_thws = image_to_patches(Image.open(path), config)  # tt/image_prep.py
out = tt_model.run(pixel_values, grid_thws)  # (h*w, 3, 14, 14), [[1, h, w]] -> (h*w/4, 7168)
```

Any Pillow mode and any image size are accepted. As HF does, an image is resized in its own mode and only
then made RGB. RGB pixels are kept as-is, even when a PNG names a transparent RGB color (tRNS).
Other modes with an alpha band or `transparency` metadata are composited onto HF's chessboard (8 px squares
of 255 and 180, `reference/preprocessor_config.json`); the rest are converted to RGB.
`resize_array` takes uint8 RGB pixels only: an image converted to RGB first has lost its alpha, and if it is
resized it can differ from HF in other modes too (Pillow resizes P and 1 with nearest neighbour). HF's resize keeps
the image's whole patches to `in_patch_limit` (65,536), but it rounds them down and pads to 28 px
afterwards, so the padded grid can be larger: at most 67,320 patches (510x132, from a 1889x7377
image). The padded length also holds every video chunk: a 4-frame chunk is one sequence, each frame
resized to `in_patch_limit_each_frame` (16,384), and the largest chunk is 4 x 17,856 = 71,424 patches
(496x36 frames, from a 489x7081 frame). `max_patches` is that rounded up to a
multiple of 6,144 (4 chips x the least common multiple of 128 rows, a 32-row tile after the 2x2 merge, and
ring attention's Q and K chunks of 192 and 512 rows): 73,728.

## Weights

Tests that build the `reference` fixture are marked `@SYNTHETIC`, `@REAL` or both, and run once per
mark (ids `synthetic` and `real`; select with `-m synthetic` or `-m real`):

- `synthetic`: seeded random weights, with norm weights drawn around 1 so a norm that fails to load
  shows up.
- `real`: the checkpoint at `KIMI_K3_HF_MODEL`; skipped when it is unset. Only the shards with
  `vision_tower.*` and `mm_projector.*` keys are read, so `model.safetensors.index.json`,
  `config.json`, `model-00095-of-000096.safetensors` and `model-00096-of-000096.safetensors` are
  enough for the vision weights. The real media encoder test also needs `tiktoken.model` and
  `tokenizer_config.json` in that folder.

The checkpoint-free media tests generate a small local tokenizer. Only `test_media.py`'s two
comparisons against the checkpoint's own tokenizer and chat template require `$KIMI_K3_HF_MODEL`.

CPU tests use random weights only (`test_load_checkpoint.py` reads the checkpoint itself). On device,
only attention, the MLP, the projector and what contains them (block, full model, full size) use the
checkpoint.

Per-layer tests run layers 0, 13 and 26 (`@SAMPLED_LAYERS`), or only the layer in
`MOONVIT_TEST_LAYER`. The full-size layer test runs all 27 (`@ALL_LAYERS`) and ignores the variable.

## Tests

Each test runs a TT module and the reference on the same input and compares them with
`assert_quality` (`tests/common.py`): PCC and relative RMSE (RMS error over the reference's standard
deviation) are asserted, CCC and the largest differences are logged.

```bash
# CPU
pytest models/experimental/kimi_k3_moonvit_v2/tests/test_reference.py \
       models/experimental/kimi_k3_moonvit_v2/tests/test_image_prep.py \
       models/experimental/kimi_k3_moonvit_v2/tests/test_host_prep.py \
       models/experimental/kimi_k3_moonvit_v2/tests/test_load_checkpoint.py \
       models/experimental/kimi_k3_moonvit_v2/tests/test_module.py \
       models/experimental/kimi_k3_moonvit_v2/tests/test_goldens.py \
       models/experimental/kimi_k3_moonvit_v2/tests/test_quality.py \
       models/experimental/kimi_k3_moonvit_v2/tests/test_media.py

# Device, one P150: the parts that work on each row alone
pytest models/experimental/kimi_k3_moonvit_v2/tests/test_linear.py \
       models/experimental/kimi_k3_moonvit_v2/tests/test_rms_norm.py \
       models/experimental/kimi_k3_moonvit_v2/tests/test_rope.py \
       models/experimental/kimi_k3_moonvit_v2/tests/test_patch_embed.py \
       models/experimental/kimi_k3_moonvit_v2/tests/test_vision_mlp.py \
       models/experimental/kimi_k3_moonvit_v2/tests/test_patch_merger.py \
       models/experimental/kimi_k3_moonvit_v2/tests/test_projector.py

# Device, LoudBox ring: everything with attention
pytest models/experimental/kimi_k3_moonvit_v2/tests/test_vision_attention.py \
       models/experimental/kimi_k3_moonvit_v2/tests/test_vision_block.py \
       models/experimental/kimi_k3_moonvit_v2/tests/test_vision_model.py \
       models/experimental/kimi_k3_moonvit_v2/tests/test_media_encoder.py

# Simulator (ttsim): the `_small` variants of the row-wise tests; also run on hardware.
# With TT_METAL_SIMULATOR set, every other device test is skipped.
pytest models/experimental/kimi_k3_moonvit_v2/tests -m simulator
```

Ring tests (`ring1x4`) run on row 0 of any system mesh 4 chips wide (LoudBox 2x4, Galaxy 8x4) and skip
elsewhere. CI (Blaze models prefill, `kimi_k3_moonvit`) runs `-m real -k "real_rows_from_each_chip or
model_trace_perf or small_image or vision_model_video or encode_video"` on a Galaxy, with the MXFP4 checkpoint on Weka (`KIMI_K3_HF_MODEL`, set in the job);
`test_vision_model_small_image` runs the full model on a 48x48-patch
image against an fp32 CPU reference computed in the test; `test_full_size_model_trace_perf` (random or real weights) asserts the traced model's
time is within the system mesh's `MODEL_TRACE_LIMIT_MS` (lower and upper) and checks no output, in two cases: `image`, 144x496 (the largest
video chunk's patch count, one frame), and `video`, the largest video chunk, 4x496x36, through the 4-frame merge-and-project trace. A case
with no limits for the system mesh logs its time and skips.
CI runs it on `bh_sc1`, the 8 kW (power-capped) Galaxy pool.
Row-wise tests run on one P150 (`p150`) standing in for one ring chip: it runs that chip's 18,432-row
quarter of the padded sequence (`MeshRows`).

Image sizes (`tests/common.py`):

| Tag | Used by | Images | Golden |
|---|---|---|---|
| `PADDING_LAYOUT_GRIDS` | Row-wise tests | `full` 256x288 and `max_side` 512x144 fill the padded length, `partial` 250x250 ends inside a tile, `small` 40x100 is mostly padding | The real rows of the quarter the P150 runs (the last ring chip holding real rows) |
| `ATTENTION_GRIDS` | Attention, block, full model | 64x64, 40x100; all real rows on chip 0 | Every row; kept small because the golden builds L x L scores |
| `REAL_ROWS_FROM_EACH_CHIP_ASSERTED_GRIDS` | `*_real_rows_from_each_chip` attention and block tests | `full`, `max_side`, `partial` | fp32 on `SAMPLED_ROWS_PER_CHIP` rows of each chip, checked chip by chip |
| `SIMULATOR_GRID` | `_small` tests | 6x20 in a config padded to 512 rows (128 per chip) | Every row |

Full size (`test_full_size.py`, LoudBox, checkpoint only): two images, each with real rows on every
chip: 256x256 (65,536 of the 73,728 rows), 510x132 (67,320 rows, the largest grid the processor makes) and
144x496 (71,424 rows, the patch count of the largest video chunk, as one image).
Each layer, the full encoder and the full model are compared against reference outputs saved once
by `tests/goldens.py`. They are fp32 because the bf16 reference rounds more than the device in
deeper layers. The tests skip until the outputs exist:

```bash
export KIMI_K3_HF_MODEL=/path/to/Kimi-K3
export MOONVIT_GOLDEN_DIR=/path/to/goldens
python -m models.experimental.kimi_k3_moonvit_v2.tests.goldens --grid 256x256   # resumable
python -m models.experimental.kimi_k3_moonvit_v2.tests.goldens --grid 510x132
python -m models.experimental.kimi_k3_moonvit_v2.tests.goldens --grid 144x496
pytest models/experimental/kimi_k3_moonvit_v2/tests/test_full_size.py
```

The `_trace` variants (layer, encoder, model) capture the same forward in a trace, require the first
replay to match the untraced run exactly, then log the time per replay. The model one also logs a
host-in, host-out run.

```bash
pytest models/experimental/kimi_k3_moonvit_v2/tests/test_full_size.py -k trace
```
