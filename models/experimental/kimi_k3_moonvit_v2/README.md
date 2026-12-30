# Kimi-K3 MoonViT-V2 vision encoder

The vision path of [Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3): patch embedding (14x14 px patches), 27
encoder blocks, the final norm, the 2x2 patch merger and the projector to the language model's width (7168). One still
image, or one video chunk of up to 4 frames, per call; no packing. For a chunk, each frame's position embeddings get
the fixed time embedding, RoPE repeats per frame, attention runs over every frame together, and the merger averages
each window over the frames (`tt/patch_merger.py`). Videos are sampled at up to 8 frames a second, each frame resized
to 16,384 patches (a quarter of an image's), fewer frames over the 655,360-patch budget or over 640 frames, frames
under 39 tokens a chunk rejected (both limits ours), and grouped in chunks of up to 4 (`tt/video_prep.py`, following
SGLang's Kimi-K3 video path, which matches Moonshot's hosted API; Moonshot has released no K3 video processor).

Layout: a ring of 4 Blackhole chips along mesh axis 1 (`(1, 4)` mesh, 2 links, `FABRIC_2D_TORUS_X`); on a LoudBox
(2x4) the tests use the first row. Patches are put in window order (each 2x2 merge window's four patches consecutive),
padded to the length of their bucket (see [Buckets](#buckets)) and split along the ring, so the merger is a reshape on
each chip. Attention is ring attention with the padding masked; everything else is sequence parallel. Weights are bf16
and replicated. Activations are bf16, except the encoder's residual stream, which is fp32 (`tt/vision_block.py`).
Activations are in DRAM, except in the encoder blocks: the norm outputs, the wo and fc1 outputs and the RoPE tables
for each layer's RoPE calls are in L1, and none is allocated while a ring attention runs. All matmuls accumulate in
fp32. The encoder's linears (wqkv, wo, fc0, fc1) are HiFi3 with packer L1 accumulation, and ring attention is HiFi3
with the approximate exp (`tt/model_config.py`); the norms, patch embed and projector are HiFi4. The linears run
`ttnn.experimental.minimal_matmul`, except patch embed, which runs `ttnn.linear` with a 2D program config
(`tt/linear.py`), with block sizes per layer and bucket in `tt/bucket_config.py`. The encoder norms, which cast the
fp32 residual stream to bf16, and the final norm run `ttnn.experimental.dit_fused_distributed_rmsnorm` without a
cluster axis (`tt/rms_norm.py`).

## Buckets

A grid is padded to one of 16 lengths, or buckets: the shortest that serves its frame count and holds its t\*h\*w
patches (`tt/bucket_config.py`: `BUCKETS`, `select_bucket`).

| Bucket | Rows per chip | Frame counts | Example inputs (patches) |
|---|---|---|---|
| 1,024 | 256 | 1, 2 | Icons and thumbnails, two 224x224 frames (512) |
| 2,048 | 512 | 1, 2, 4 | 512x512 (1,444), 640x480 (1,656) |
| 4,096 | 1,024 | 1, 2, 4 | 768x768 (3,136) |
| 6,144 | 1,536 | 1 to 4 | 1024x1024 (5,476), 1280x720 (4,784), four 640x360 frames (4,784) |
| 8,192 | 2,048 | 1, 2, 4 | 1536x1024 (8,140) |
| 10,240 | 2,560 | 1, 2, 4 | Four 854x480 frames (8,928) |
| 12,288 | 3,072 | 1 to 4 | 1920x1080 (10,764), an A4 page at 150 dpi (11,340) |
| 16,384 | 4,096 | 1, 2, 4 | 1170x2532 phone screenshot (15,288) |
| 20,480 | 5,120 | 1, 2, 4 | 2560x1440 (19,136), four 1280x720 frames (19,136) |
| 24,576 | 6,144 | 1 to 4 | 2048x2048 (21,904) |
| 30,720 | 7,680 | 1 to 4 | 2880x1800 (26,780) |
| 36,864 | 9,216 | 1 to 4 | Images between the sizes above and below |
| 45,056 | 11,264 | 1, 2, 4 | 3840x2160 (43,056), an A4 page at 300 dpi (44,856), four 1920x1080 frames (43,056) |
| 55,296 | 13,824 | 1 to 4 | Images between the sizes above and below |
| 67,584 | 16,896 | 1 to 4 | Every image the processor makes (at most 67,320), four 3840x2160 frames (67,424) |
| 73,728 | 18,432 | 1 to 4 | Every video chunk (at most 71,424) |

A grid whose frame count its shortest fitting bucket does not serve goes to the next that does: 3-frame chunks start at
6,144. Every frame count needs a bucket that holds `max_patches`, the most patches a grid may have, so the longest
serves all four. The processor's own inputs never use some of the pairs: images in 73,728, 2-frame chunks in 45,056 and
longer, and 3-frame chunks in 67,584 and 73,728 (`processor_reaches` in `tests/grids.py`).

The model graph and the weights are shared. Each bucket has its own device inputs, op configs, ring attention gather
buffers and traces: one encoder trace, and one merge-and-project trace per frame count. The op configs (`OpConfigs`:
the attention chunk sizes and every linear's block sizes) are arguments of the modules' `forward`. All buckets have
the same values, which are not tuned per bucket.

A bucket's length must be a multiple of 512 rows (4 chips x 4 patches per merge window x 32 rows per tile) times the
least common multiple of the frame counts it serves: 512 for images only, 6,144 for all four
(`bucket_length_multiple`). The attention chunk sizes must be multiples of 32, and their buffers must fit in a core's
L1: with K chunks of 512 rows, Q chunks can be at most 192. They do not have to divide a chip's rows, but then a chunk
is partly empty: Q = 192 divides them only in the buckets that serve every frame count, and K = 512 in all but 1,024.

To add a bucket, add a `BucketConfig` to `BUCKETS`, with its own full set of op configs: there are no defaults.
Then add its test grids to `BUCKET_GRIDS` in `tests/grids.py`, the one table the per-bucket tests use.
Also add its two perf grids to `PERF_CASES` there, with time limits once it has been timed.

`ModelTraces` (`tt/trace.py`) allocates and captures all of them together, in an order that keeps a replay of one from
writing over what another needs; the output of a replay must be read before the next one. All traces share the trace
region, `TRACE_REGION_SIZE`.

## How the values were chosen

How the bucket lengths were picked:

- **Longest two:** 73,728 is the largest video chunk, 71,424 patches, rounded up to a multiple of 6,144. 67,584 is the
  largest image, 67,320 patches, rounded up the same way.
- **Most of the others:** a little above the patch counts of common image and video sizes (the table above). The sizes
  were chosen by hand, not from a measured mix of inputs.
- **36,864 and 55,296:** between two of those, to keep the steps small. From 6,144 up, each bucket is at most a
  third longer than the one before.

How the op configs, the same in every bucket of `BUCKETS`, were picked:

- **Block sizes:** swept on one Blackhole chip (12x10 worker grid) at each layer's production shape at the time: one
  ring chip's share of a 67,584-row padded length, 16,896 rows (a quarter of that for the projector), with each layer's
  kernel config and with its input and output in DRAM or L1 as in the model. `wqkv` and `fc0` read their norm's output
  from L1, and `wo` and `fc1` write theirs to L1; an L1 tensor and the matmul's circular buffers share each core's L1,
  which caps the block sizes those four can use. Subblocks hold at most 4 tiles, since fp32 accumulation halves the
  destination register. `wqkv` was swept on its own with `minimal_matmul_split`. Patch embed uses `ttnn.linear`, which
  was faster than `minimal_matmul` in that sweep.
- **Attention chunk sizes:** Q = 192 and K = 512, swept together on a LoudBox ring at production shapes, with real patch
  counts from 1,024 to 67,320. K chunks of 1,024 did not fit in L1 with any Q chunk size swept.

Two other choices were made for speed:

- **Fabric packets** (`tt/ccl.py`): 15,232 bytes instead of the default 4,352. Ring attention's K/V all-gather moves
  each chip's whole padded K and V on every call; in a sweep on a LoudBox ring the op was faster with the larger
  packets, most of all at small images, and its outputs were unchanged.
- **Merger reshape** (`tt/patch_merger.py`): on row-major rows, which was faster on one chip at the production shape
  than a reshape of the tiled tensor.

The LoudBox time limits in `PERF_CASES` (`tests/grids.py`) are set around the average of three separate runs with real
weights: about 5% either side in the 24,576 and 73,728 buckets, and about 15% in the 6,144 one, because a small image's
time differed by that much between two days. The headroom keeps run-to-run noise from failing the test. Only the image
of the 24,576 bucket and both grids of the 6,144 and 73,728 ones have LoudBox limits, and only 73,728 has Galaxy
limits: the rest have not been timed there.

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
| `tt/host_fill.py` | Device inputs built on the host, fast and only for the image's rows, in window order. The same values, bit for bit, as the readable form in `tests/host_prep.py`: patches from uint8 pixels through a table of the 256 normalized values, the position table interpolated as a batch of channel chunks, RoPE tables as sums of per-axis tables |
| `tt/model_config.py` | `MoonViTConfig`, the grid check, `VisionParallel`, the compute kernel config |
| `tt/bucket_config.py` | The buckets: `BucketConfig`, `OpConfigs`, `BUCKETS`, `select_bucket`, and the checks on them |
| `tt/bucket.py` | `Bucket`: one bucket on device, with its inputs, op configs and traces |
| `tt/module.py` | `Module`, `ModuleList`, `Parameter`, state-dict loading, `save`/`load`, `load_cached` |
| `tt/linear.py`, `tt/rms_norm.py` | The leaf layers |
| `tt/ccl.py` | `ParallelFactor` and `TT_CCL` (links, topology, ring-attention semaphores and buffers), and the ring's mesh axis, fabric config, fabric packet size and link count |
| `tt/device_input.py` | `DeviceInput`: a per-image input allocated once and rewritten in place, so a trace can replay it. Its host side is a staging buffer in the device's byte layout that a host tensor borrows; a write fills only the new rows, clears the rows the last write left, and copies with no ttnn conversion |
| `tt/patch_embed.py`, `rope.py`, `vision_attention.py`, `vision_mlp.py`, `vision_block.py` | One TT module per encoder part |
| `tt/patch_merger.py`, `tt/projector.py` | `TT_Patch_Merger` (no weights) and `TT_Projector` |
| `tt/vision_model.py` | `TT_MoonViT_Vision_Tower` (patch embed, encoder, merger) and `TT_MoonViT_Vision_Model` (tower, projector). `prepare_inputs` / `prepare_image` write an image's inputs into the shortest bucket that holds it, or into a given one, and return the bucket and the frame count, which `forward` takes; the position embeddings, RoPE tables and `logical_n` are written only when the bucket's grid changes. `read_output` reads only the chips with real rows |
| `tt/trace.py` | `Trace`: captures one forward and replays it. `ModelTraces`: the traces of every bucket of the model, as production uses them |
| `service/media.py` | `KimiK3Media`, the module the encoder service loads: `prepare_image` (the decoded PIL image in its own mode, `resize_image`) and `prepare` (a uint8 RGB array, `resize_array`: the item holds uint8 pixels, and `encode` makes the patches, straight into the device inputs), `expansion` (the image's prompt as HF's processor writes it, `<\|media_begin\|>image WxH<\|media_content\|>`, `n_tokens` = h*w/4 `<\|media_pad\|>`, `<\|media_end\|>`; W and H are the size before the resize; tokenized with Kimi's tokenizer, which the constructor loads once per process from a local checkpoint folder, its `weights_path` argument or else `$KIMI_K3_HF_MODEL`, and never downloads), `stored_nbytes`, and `load` / `encode` / `close`, which run the model on the ring through two traces of the item's bucket, the encoder's (patch embed through the final norm, one per bucket) and a merge-and-project one (merger and projector, one per bucket and frame count t, reading the encoder trace's output), and copy each chip's rows straight into the slot. A video is served a segment at a time: `plan_video(info)` takes the `models/common/video_info.py:VideoInfo` the service measured (frame count, average rate, displayed size) and returns the segments, whose `frame_indices` the service decodes, `prepare_video_segment(frames, segment)` converts and resizes one segment's decoded `av.VideoFrame`s into an item (`K3VideoItem`), `expansion(segment)` is the segment's start time and pads, with `<\|media_begin\|>video WxH<\|media_content\|>` before the first segment's and `<\|media_end\|>` after the last's, and `encode` writes each segment's rows into a stored value of its own under a `video` header. The frontend's slot for a video is `<\|media_content\|>` and for an image `<\|media_pad\|>` (`placeholder_token_ids`); the rows sit on `<\|media_pad\|>` for both (`embedding_token_ids`). The option `stub_embeddings` writes seeded rows with no chip |
| `service/format.py` | The stored value: a 16-byte `Header` with the media kind, then `n_tokens` x 7168 bf16 rows |
| `tests/host_prep.py` | The readable form of the device inputs: patch rows, position embeddings, RoPE cos/sin, window order, padding to the bucket's length. Checked against the reference |
| `tests/` | Shared helpers (`common.py`, `conftest.py`), those of the attention and block tests (`ring_layer.py`) and of the media module's (`media_helpers.py`), the input shapes (`grids.py`), CPU tests, one device test file per part, the full-size tests, and `goldens.py` (their saved reference outputs) |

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
image). The longest bucket holds every video chunk too: a 4-frame chunk is one sequence, each frame
resized to `in_patch_limit_each_frame` (16,384), and the largest chunk is 4 x 17,856 = 71,424 patches
(496x36 frames, from a 489x7081 frame). The longest bucket, and
`max_patches`, is that rounded up to a multiple of 6,144, the multiple for every frame count: 73,728.

## Weights

Tests that build the `reference` fixture are marked `@SYNTHETIC`, `@REAL` or both, and run once per
mark (ids `synthetic` and `real`; select with `-m synthetic` or `-m real`):

- `synthetic`: seeded random weights, with norm weights drawn around 1 so a norm that fails to load
  shows up.
- `real`: the checkpoint at `KIMI_K3_HF_MODEL`; skipped when it is unset. Only the shards with
  `vision_tower.*` and `mm_projector.*` keys are read, so `model.safetensors.index.json`,
  `config.json`, `model-00095-of-000096.safetensors` and `model-00096-of-000096.safetensors` are
  enough for the vision weights. The media encoder tests also need `tiktoken.model` and
  `tokenizer_config.json` in that folder.

The checkpoint-free media tests generate a small local tokenizer. Only `test_media.py`'s two
comparisons against the checkpoint's own tokenizer and chat template require `$KIMI_K3_HF_MODEL`.

CPU tests use random weights only (`test_load_checkpoint.py` reads the checkpoint itself). On device,
only attention, the MLP, the projector and what contains them (block, full model, full size, media module) use the
checkpoint; the full model, full-size and media module tests use nothing else, so they skip without it.

Attention, block and MLP tests run layers 0 and 26 (`@SAMPLED_LAYERS`); `MOONVIT_TEST_LAYER` runs one other layer in
place of them. The encoder linear and norm tests use random weights only, so they run layer 0. The full-size layer
test runs all 27 (`@ALL_LAYERS`) and ignores the variable.

## Tests

Each test runs a TT module and the reference on the same input and compares them with
`assert_quality` (`tests/common.py`): PCC and relative RMSE (RMS error over the reference's standard
deviation) are asserted, CCC and the largest differences are logged. Each relative RMSE limit is about twice the largest
value measured on Blackhole over the test's cases, rounded up, except those of `test_media_encoder.py` (below).
The buckets other than 6,144, 24,576 and 73,728 have not been measured.

The relative RMSE limits in `test_media_encoder.py` come from these errors against the fp32 reference, with the real
weights on noise inputs:

| Input | Device | bf16 reference |
|---|---|---|
| Video chunks of 4 frames | 3.6-6.0% | 2.2-6.2% (all chunks) |
| Video chunks of 1 to 3 frames | Up to 8.8% | 2.2-6.2% (all chunks) |
| 4x6-patch image | 13.3% | 8.8% |
| 10x4-patch image | 6.5% | 2.5% |

```bash
# CPU
pytest models/experimental/kimi_k3_moonvit_v2/tests/test_reference.py \
       models/experimental/kimi_k3_moonvit_v2/tests/test_image_prep.py \
       models/experimental/kimi_k3_moonvit_v2/tests/test_video_prep.py \
       models/experimental/kimi_k3_moonvit_v2/tests/test_host_prep.py \
       models/experimental/kimi_k3_moonvit_v2/tests/test_load_checkpoint.py \
       models/experimental/kimi_k3_moonvit_v2/tests/test_module.py \
       models/experimental/kimi_k3_moonvit_v2/tests/test_buckets.py \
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
elsewhere. CI (Blaze models prefill, `kimi_k3_moonvit`) runs the tests marked `@CI`, with real weights only
(`-m "ci and real"` on the `tests` folder), on a Galaxy with the MXFP4 checkpoint on Weka (`KIMI_K3_HF_MODEL`, set in
the job). To add a test to CI, mark it `@CI`.
`test_vision_model_small_image` runs the full model on a 28x32-patch and a 48x48-patch
image against an fp32 CPU reference computed in the test; `test_model_trace_perf` (real weights only) loads and traces
the model once, times an image and a video chunk in every bucket (`PERF_CASES`), and asserts each time is within
the case's limits for the system mesh (lower and upper). It checks no output. A grid with no limits for
the system mesh only logs its time.
CI runs it on `bh_sc1`, the 8 kW (power-capped) Galaxy pool.
Row-wise tests run on one P150 (`p150`) standing in for one ring chip: it runs that chip's
quarter of the padded sequence (`ChipRows`), 256 to 18,432 rows.

Row-wise, attention and block tests run each bucket (ids `1024` to `73728`), and `test_vision_model.py` runs
each grid in every bucket that holds it. Buckets are compared with the reference, not with each other: their outputs
can differ slightly. Within a bucket, traced and untraced outputs must match exactly. `test_replay_alternates_buckets`
replays every bucket's traces in turn; run it with `TT_METAL_TRACE_ALLOC_TRACKING=1` to also have ttnn check for
buffers a replay could overwrite.

Input shapes, all in `tests/grids.py`:

| Tag | Used by | Images | Golden |
|---|---|---|---|
| `BUCKET_GRIDS` | Every test that runs bucket by bucket | The one table of grids per bucket, by frame count and name. The model picks that bucket for all but the small ones (checked by `test_buckets.py`). The media module tests and `test_replay_alternates_buckets` use the `large` grid of each frame count and let the model pick the bucket; the media module tests skip those the processor's inputs never go to (`processor_reaches`) | For those: the untraced run, bit for bit |
| `BUCKET_IMAGES` | RoPE, patch embed and patch merger | The images of `BUCKET_GRIDS`, per bucket: `full` and `max_side` (512 patches high) fill it, `large` ends inside a tile, `small` is mostly padding | The real rows of the quarter the P150 runs (the last ring chip holding real rows) |
| `BUCKET_PATCH_COUNTS` | Linear, norm, MLP and projector | `BUCKET_IMAGES` without `max_side`: their input depends only on the number of patches, which `full` shares | As above |
| `BUCKET_VIDEOS` | Patch merger | The video chunks of `BUCKET_GRIDS`: `large` for every frame count of the bucket, `small` 2x8x12 | As above |
| `BUCKET_IMAGES_ON_EVERY_CHIP` | `*_real_rows_from_each_chip` attention and block tests | The `full`, `max_side` and `large` images of `BUCKET_GRIDS` | fp32 on `SAMPLED_ROWS_PER_CHIP` rows of each chip, checked chip by chip |
| `SHARED_GRIDS` | Attention, block, full model | The one table of grids that belong to no one bucket: each runs in every bucket that holds it. Grouped by the tests that run them | fp32 on every row; kept small because the golden builds L x L scores |
| `ATTENTION_GRIDS`, `BUCKET_ATTENTION_GRIDS` | Full model; attention and block | The `attention_block_model` group of `SHARED_GRIDS`, 28x32, 64x64 and 40x100, and the same with every bucket that holds each; all real rows on chip 0 in the buckets of 16,384 rows and more | As above |
| `MODEL_SMALL_IMAGE_GRIDS`, `MODEL_VIDEO_GRIDS` | Full model | The `model_small_image` group, 28x32 and 48x48, and the `model_video` group, 2x20x24, 3x16x20, 4x20x24 and 4x70x68 | As above |
| `SERVICE_INPUTS` | Media module | Small images and videos in pixels, each in the shortest bucket that serves its frame count: 1,024, 2,048 or 6,144 | Every row |
| `FULL_SIZE_IMAGES` | `test_full_size.py` | 256x256 and 510x132, in the 67,584 bucket, and 144x496, in the 73,728 one | Saved outputs, see below |
| `PERF_CASES` | `test_model_trace_perf` | An image and a video chunk per bucket, with their time limits where it has been timed: the chunk has 4 frames, 2 in the 1,024 bucket | None, time only |
| `SIMULATOR_GRID` | `_small` tests | 6x20 in a test bucket of 512 rows (128 per chip) | Every row |
| `HOST_PREP_GRIDS` | CPU tests of the host prep | By frame count; not tied to a bucket | Every row |

Full size (`test_full_size.py`, LoudBox, checkpoint only): three images, each with real rows on every
chip: 256x256 (65,536 of the 67,584 rows), 510x132 (67,320 rows, the largest grid the processor makes) and
144x496 (71,424 of the 73,728 rows, the patch count of the largest video chunk, as one image).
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
