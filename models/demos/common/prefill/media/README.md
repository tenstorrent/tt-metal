# Adding media input to a model

This is what a model team builds in tt-metal to serve media input for a new model, and which existing code to
copy. Three models support media: MiniMax-M3 (images), Kimi K3 / K3.1 (images and video) and GLM-5.4 (images). The
serving side (frontend, adapter, engine, encoder service) lives outside tt-metal; this page describes only what it
expects from tt-metal.

## How a media item reaches the model

A media item (one image, or one segment of a video) becomes N embedding rows before prefill reaches its
positions. Prefill overwrites the N row positions of the prompt with those rows. Decode only reads the KV cache and
never sees media.

1. **Expand.** The encoder service decodes the source and calls the model's media module: `prepare_image` for an
   image, or `plan_video` and then `prepare_video_segment` per segment for a video, then `expansion`. The adapter
   replaces the source's one placeholder token in the prompt with the returned token runs.
2. **Encode.** When the prefill worker asks for it (by default on demand, after the engine admits the request), the
   service calls `encode` on its own chips and writes the item's stored value (a header, then N bf16 rows) into the
   media embedding store (Mooncake), under a 32-byte media key. A video has one item, one stored value and one key
   per segment.
3. **Splice.** The engine sends prefill each forward's media refs (`MediaRef`: chunk index, `[start_pos, end_pos)` and
   media key). The first prefill rank fetches the values, lays out the rows for its chips and writes them over the
   token embeddings at those positions, before the first layer.

The tt-metal pieces are the media module (Expand and Encode) and the splice (Splice). The code shared by every model:

| Path | What it is |
|---|---|
| `models/common/multimedia_store/` | `EmbeddingReader` (`reader.py`), the Mooncake reader (`mooncake_store.py`) and its `PREFILL_MEDIA_STORE_*` config (`config.py`) |
| `models/common/video_info.py` | `VideoInfo`, what the service measures of a video before `plan_video` |
| `models/demos/common/prefill/media/` (this folder) | `fetch_media`, `image_rows`, `media_rows` and `report_failed` (`fetch.py`); `plan_media_splice` (`plan.py`); `MediaSpliceBuffers` and `splice_media` (`splice.py`); `StubEmbeddingReader` (`stub_reader.py`) and `stub_media_key` (`stub_keys.py`) |
| `models/demos/common/prefill/prefill_chunk.py` | `MediaRef`, its H2D metadata layout and `validate_media_refs` |
| `models/demos/common/prefill/docs/ADDING_A_PREFILL_MODEL.md` | The prefill adapter and runtime interfaces the splice plugs into |

## The media protocol

The encoder service loads a media module by import path (`--module package.module:Class`), builds it from the
checkpoint's `config.json` and calls the members below. A module needs no base class: implement the members, as
`KimiK3Media` (`models/experimental/kimi_k3_moonvit_v2/service/media.py`) does.

```python
class MyModelMedia:
    placeholder_token_ids: dict[str, int]  # per kind, the token the chat template renders once per source
    embedding_token_ids: dict[str, int]    # optional: per kind, the token that gets rows (default: placeholder)
    device_params: dict                    # how the service opens the mesh (see below)

    def __init__(self, hf_config: dict, weights_path: str | None = None): ...
        # weights_path is passed only if the constructor declares it (to find a tokenizer, for example)

    # Thread-safe, no device, no ttnn import. Called on the service's prepare threads.
    def prepare_image(self, image: PIL.Image.Image) -> Item: ...        # the decoded image, alpha included
    def plan_video(self, info: VideoInfo) -> list[Segment]: ...          # video only: the segments, decodes nothing
    def prepare_video_segment(self, frames: Sequence[av.VideoFrame], segment: Segment) -> Item: ...  # video only
    def expansion(self, item: Item | Segment) -> list[tuple[int, int]]: ...  # (token_id, count) runs
    def stored_nbytes(self, item: Item) -> int: ...                     # size of the value encode writes

    # Not thread-safe: the service calls these from one thread per worker process.
    def load(self, mesh_device, weights_path: str, kind: str, options: dict) -> None: ...
    def encode(self, items: list[Item], out: list[memoryview]) -> None: ...
    def close(self) -> None: ...
```

- `placeholder_token_ids` has one entry per kind the model takes (`"image"`, `"video"`). `embedding_token_ids` names
  the token that gets rows when it differs from the placeholder: Kimi renders `<|media_content|>` once per video but
  puts the video's rows on `<|media_pad|>`.
- `prepare_image` checks and resizes one image exactly as the Hugging Face processor does, and returns an item that
  holds what `encode` needs (resized uint8 pixels and the token grid, as `K3Image` does). It gets the PIL image in its
  decoded mode, alpha included; match what the processor does with each mode (Kimi composites alpha onto a
  chessboard). The service closes the image when `prepare_image` returns: copy anything the item needs. The item
  must be picklable. A `ValueError` fails that request with HTTP 400.
- `plan_video` gets the `VideoInfo` the service measured (frame count, average frame rate, displayed size) and
  returns the segments in order. A segment names its source frames in `frame_indices`, ascending, and carries what
  `expansion` needs. `prepare_video_segment` gets those frames, decoded in their source pixel format and already
  rotated, and returns a picklable item, the video counterpart of `prepare_image`. Both raise `ValueError` for input
  the model does not take.
- `expansion` returns the runs that replace the source's placeholder in the prompt: for an image, its item; for a
  video, each segment in turn (the segment from `plan_video`, not its item). Rows go on the runs of
  `embedding_token_ids[kind]`, one row per position; every other token (begin and end markers, a size string, a
  timestamp) is embedded from its id. An image has one such run, for example MiniMax-M3's
  `[(start, 1), (placeholder, N), (end, 1)]`, and so does each video segment. End an image's runs, and a video's last
  segment, with a token that carries no row (an end marker): the engine refuses a media span on the last prompt
  position.
- `stored_nbytes(item)` is the size in bytes of the item's stored value. The service allocates an output buffer of
  exactly that size for `encode` to write into, and stores it as one value.
- `load` builds the encoder on a mesh the service opened with `device_params`, and compiles or captures everything
  it can. With `options["stub_embeddings"]`, `load` touches no device and `encode` writes seeded stand-in rows; a
  module must work that way.
- `encode` gets one output buffer per item (`out[i]` for `items[i]`): a writable, C-contiguous `memoryview` of
  `stored_nbytes(item)` bytes, and writes the item's stored value into it. Check every buffer's size and layout before
  writing anything, and free device tensors on failure.
- `close` frees what `load` built. The mesh is the service's: leave it open.

`device_params` is how the service opens the mesh: it sets `fabric_config`, if present, with
`ttnn.set_fabric_config`, then passes the open arguments (`trace_region_size`, for example) to
`ttnn.open_mesh_device`.

Note: the module never computes the media key. The service keys a source by the SHA-256 of its bytes (the base64 text
of a data URI, or the downloaded bytes of a URL). Preparing and `encode` must be deterministic in the source bytes and
the deployment's options.

### Stored value

Each model owns its stored-value module, `format.py`, written by `encode` and read by prefill. MiniMax-M3 and Kimi
use the same layout: a 16-byte header (`uint8` media-kind index, 15 pad bytes), then N rows of `hidden` bf16 values.
GLM-5.4's header also holds the image's token rows and columns for M-RoPE (`uint32` each, in bytes 8-15; zeros for
none). Prefill gets N from the ref (`end_pos - start_pos`) and checks the value against it.

```python
# models/demos/minimax_m3/multimodal/format.py, models/experimental/kimi_k3_moonvit_v2/service/format.py
class Header:                                   # Header("image").write(buf); Header.read(buf).kind == "image"
    kind: str
def stored_nbytes(n_tokens: int, hidden: int) -> int: ...   # 16 + n_tokens * hidden * 2
def embeddings(buf: memoryview, hidden: int) -> np.ndarray: ...  # [n_tokens, hidden] uint16 view after the header
```

The prefill side (`image_rows` and `media_rows` in `fetch.py`) and `StubEmbeddingReader` use exactly these three
names: a new model's `format.py` must provide them with the same meaning, even if its header differs.

## Media refs in prefill

With `PREFILL_MEDIA_MAX_REFS` = K > 0 (the same on every rank and in the engine; adapters get it as
`PrefillRunParams.media_max_refs`), the first rank's H2D metadata continues after the chunk records with a ref count
and up to K `MediaRef(chunk_index, start_pos, end_pos, media_key)` records (layout in `prefill_chunk.py`). The D2D,
D2H and indices records keep their sizes, except on an M-RoPE adapter (below).

For an adapter with `supports_rope_offset` (one chunk per forward), K > 0 also adds a fourth word to every chunk record:
the engine's M-RoPE offset of the media before the chunk (its `prefill_rope_offset`, which must be on), so H2D, D2D and
D2H records grow by 4 B. The D2D record also ends with the chunk's image grids (`media_grid_words`, 1 + 3K words), which
the first rank reads from its stored values and later ranks position their media tokens by; D2H acks leave them out.

- **Validate.** The runner decodes the refs and checks them with `validate_media_refs`: each overlaps a non-empty
  chunk of the forward, and they come in chunk order, then position order, without overlaps. A runtime may rely on
  that order.
- **Pass.** The runner gives them to the first rank's runtime as `media_refs=`: the forward's refs to
  `prefill_forward`, or each chunk's own refs, renumbered to `chunk_index=0`, to `prefill_chunk`. It passes the
  keyword only when there are refs.
- **Positions.** `start_pos` and `end_pos` are absolute prompt positions of the chunk's request (its KV-cache
  positions). A ref names the whole item even when only part of it falls in the chunk: an item that spans several
  chunks has a ref in each, and the runtime replaces only the positions inside its own chunk. A video has one ref per
  segment in each chunk the segment overlaps.
- **Kimi K3.1 with DFlash2.** Start with `kimi_k3_1_dflash.json` and set `PREFILL_MEDIA_MAX_REFS=40` on all
  ranks. Use one 2,560-token chunk per forward with tracing and D2H layer acknowledgments enabled. The first rank
  splices the image rows before the attention reads that feed the drafter. Only the H2D record carries the refs.
  The D2D metadata and layer acknowledgments keep the same layout as text.
- **Refusals.** The runner refuses K > 0 for an adapter without `supports_media`, above what one H2D socket page holds,
  and with a first stage on more than one host (`PREFILL_STAGE_HOSTS`). Traced media requires `supports_traced_media`
  and `PREFILL_LAYER_ACK_D2H=1`. DFlash requires a traced, single-chunk forward.
- **MTP.** The MTP layer uses the token embeddings at media positions, not the image rows. With MTP the first rank's
  input is already embedded, and on a single rank the MTP layer reads it after the layers, so the splice must write a
  new tensor and leave that input unchanged (not overwrite or free it). The runner does not check this: an adapter
  with both `supports_media` and `supports_mtp` must test it before serving images with MTP. A splice that overwrites
  the input fails silently (MTP drafts worse); one that frees it leaves MTP reading a freed tensor.

## Integration steps

1. **Encoder.** Port the model's media encoder (for an image, the vision tower and projector) to ttnn, checked
   module by module against the Hugging Face reference with seeded random weights, then whole against the
   checkpoint on real images. Output: bf16 `[N, hidden]` rows, where `hidden` is the language model's embedding
   width. Copy from `TtMiniMaxM3VisionEncoder` (`models/demos/minimax_m3/multimodal/encoder.py`: `from_weights_path`,
   `forward`, `read_embeddings`) for a one-chip encoder, or `TT_MoonViT_Vision_Model`
   (`models/experimental/kimi_k3_moonvit_v2/tt/vision_model.py`, with `tt/trace.py` and `tt/device_input.py`) for a
   multi-chip encoder that pads every item to one of several fixed lengths and replays that length's traces.
2. **Preprocess.** For each media kind the model takes, match the Hugging Face processor bit for bit, size limits
   included. Put the limits in the kind's prepare method (`prepare_image`, `plan_video`, `prepare_video_segment`) and
   raise `ValueError` there for an item the encoder cannot take. Keep the item as uint8 pixels and leave the float
   work (normalization, patchify) to `encode`.
   - **Image.** Match the resize rule, interpolation, padding and what the model does with non-RGB input. Copy
     `KimiK3Media.prepare_image` and `resize_image` (`models/experimental/kimi_k3_moonvit_v2/tt/image_prep.py`).
   - **Video.** Match the frame sampling, the grouping of frames into segments and the per-frame resize. Copy
     `KimiK3Media.plan_video` and `prepare_video_segment`, with `plan_segments`, `segment_frames` and
     `KimiK3VideoSegment` (`models/experimental/kimi_k3_moonvit_v2/tt/video_prep.py`).
3. **Expansion.** Reproduce the processor's prompt for one image, or one video segment, as runs with one run of the
   row token. The frontend renders one placeholder token per source, and `expansion` returns everything that
   replaces it, the processor's markers included; a video's segments in order make the video's prompt. If that
   prompt depends on the item (Kimi states an image's width and height, and each segment's start time), tokenize it
   in `expansion` with the model's tokenizer, loaded once in the constructor. Copy `MiniMaxM3Media.expansion` (fixed
   markers) or `KimiK3Media.expansion` with `KimiTokenizer` and `tokenizer_source`.
4. **Media module.** Wrap steps 1 to 3 in the class above, with `format.py` beside it. Copy `KimiK3Media`: its
   `load`, `encode` and `close` handle the output-buffer checks, the stub option, a second `load`, and freeing device
   tensors on failure (`_clear_frames`). Import ttnn only in `load`, `encode` and `device_params`.
5. **Prefill splice.** On the prefill adapter (`models/demos/common/prefill/docs/ADDING_A_PREFILL_MODEL.md` covers
   the rest of the adapter), set `supports_media = True` and open the reader in `build_runtime` on
   the first rank when `params.media_max_refs > 0`: `MooncakeEmbeddingReader.open` when
   `MediaEmbeddingStoreConfig.from_env()` returns a config, else `StubEmbeddingReader(media_format, hidden)` when
   `PREFILL_MEDIA_STUB_EMBEDDINGS=1`, else refuse; close it if the build fails. Copy
   `MiniMaxM3PrefillAdapter.build_runtime` (`models/demos/minimax_m3/tt/runners/adapters/minimax_m3.py`) or
   `KimiK3Adapter._open_media_reader` (`models/demos/deepseek_v3_d_p/tt/runners/adapters/kimi_k3.py`). In the
   runtime, take `media_refs` in `prefill_forward` / `prefill_chunk` on the first rank and, right after the token
   embedding:
   - **Fetch.** `refs, rows_of, failed = fetch_media(reader, refs, media_rows(media_format, hidden), sink, failures)`:
     one batched fetch per forward. `refs` keeps the refs to splice, `rows_of(ref)` gives a ref's rows, and `failed`
     maps each failed chunk to its error. A chunk whose value cannot be served (missing, refused by the decoder, or
     the wrong size) is dropped from the splice and returned as failed; a store outage that fails the whole batch
     fails every chunk with media. `media_rows` takes any kind the model's `Header.read` accepts; `image_rows` takes
     only images.
   - **Plan.** `plan_media_splice(refs, chunks, rows_of, sp, chunk_size // sp, by_position)`. It places each row
     where the runner's block-cyclic chunk layout puts that position's token, in the forward's chip-major order. A
     model that reorders the sequence (Kimi's `is_balanced=True`, for example) must refuse media, as
     `TtKimiK3Transformer` does. Pick `by_position` from the embedding's sharding: `False` when the vocabulary is
     sharded over SP and a reduce-scatter sums the lookup (MiniMax-M3's default 2D embedding), `True` when every SP
     rank holds the full vocabulary and looks up only its own positions (Kimi, on
     `models/demos/deepseek_v3_d_p/tt/tt_parallel_embedding.py`).
   - **Splice.** Allocate `MediaSpliceBuffers` once, `refill(plan)` per forward, then `splice_media(emb, buffers)`.
   - **Report.** `report_failed(chunks, failed, sink, failures)` after the refill: a bad media item fails its own
     request (`chunk_failed`) and the rest of the forward runs. Follow the `chunk_failed` rule in
     `ADDING_A_PREFILL_MODEL.md` (after the sink interface, before 2.1). With host layer acks, pass the runtime's
     layer sink as the failure sink (MiniMax-M3's `tt_prefill_runtime.py` does); with `PREFILL_LAYER_ACK_D2H=1`, where
     there is no layer sink, use `set_chunk_failure_sink`.
   - **Warm.** In `compile`, run the splice once on zero rows under a stub key.

   Copy `TtPrefillRuntime._media_splice` and `_warm_media` (`models/demos/minimax_m3/tt/tt_prefill_runtime.py`, called
   from `TtParallelEmbedding.forward` in `models/demos/minimax_m3/tt/parallel_embedding.py`), or `KimiMediaSplice`
   (`models/demos/deepseek_v3_d_p/tt/kimi_k3/media_splice.py`) with `TtKimiK3Transformer._splice_media` and
   `warm_media` (`models/demos/deepseek_v3_d_p/tt/kimi_k3/transformer.py`).
6. **Traced splice** (only if prefill serves traced). Run the fetch, plan and refill on the host before the replay,
   outside the trace. Capture `splice_media` after the token embedding in the traced forward, over buffers allocated
   before capture at the forward's full size; a forward without media clears `is_img` and replays the same
   trace. Set `supports_traced_media = True` on the adapter; the runner also needs `PREFILL_LAYER_ACK_D2H=1`.
   Handle both ways the runner passes a traced forward's metadata:
   - **Packed.** The runner passes the forward's chunk metadata without the refs as `metadata_msg`, in its
     pre-allocated record (`_ack_metadata`).
   - **One chunk per forward.** The first rank receives the chunk record followed by the refs; the runtime copies the
     leading record on device (`_leading_record` in `models/demos/deepseek_v3_d_p/tt/tt_prefill_runtime.py`). A
     `prefill_chunk` call with refs also needs the host `slot_id`, `actual_start` and `actual_end` of that record:
     the bounds place the rows, and a failed fetch is reported against that slot. A text-only replay reads all three
     from the device metadata.

   Copy `TtKimiK3Runtime._enable_traced_media`, `prefill_forward`, `prefill_chunk` and `_stage_traced_media`
   (`models/demos/deepseek_v3_d_p/tt/kimi_k3/runtime.py`), `KimiMediaSplice.stage`, and `supports_traced_media` on
   `KimiK31Adapter` (`models/demos/deepseek_v3_d_p/tt/runners/adapters/kimi_k3_1.py`). GLM-5.4 traces one chunk
   per forward: `TtGlm54Runtime.compile` and `prefill_chunk`, and `TtGlm54Transformer.stage_media`
   (`models/demos/deepseek_v3_d_p/tt/glm54/`).
7. **Configs.** Set `PREFILL_MEDIA_MAX_REFS` (below) in the model's media manifest, and the `PREFILL_MEDIA_STORE_*`
   variables (`models/common/multimedia_store/config.py`) on the first rank's host. `PREFILL_MEDIA_STORE_BYTES` is
   the size of this host's store segment (default 1 GiB; 0 for pull mode, where the host holds nothing and reads
   every value from another host). It bounds how many values the host holds at once: a MiniMax-M3 value is at most
   6.75 MiB, a GLM-5.4 value up to 94 MiB, a Kimi value up to 230 MiB, so the default holds four of the largest Kimi
   images. Set the real size per deployment. Values read from another host also need a read buffer on top of the
   segment: it grows to the distinct values one forward reads remotely (whole values, not only the rows it splices),
   up to 230 MiB per Kimi image; with the default `rdma` protocol it is pinned and counts against `ulimit -l`. Copy
   `models/demos/deepseek_v3_d_p/tt/runners/manifests/kimi_k3_1_media.json`.
8. **Tests.** See [Testing](#testing).

### Sizing `PREFILL_MEDIA_MAX_REFS` (the engine's `max_media_refs`)

K is the most media refs one forward carries ([Media refs in prefill](#media-refs-in-prefill)). Set the same K in
prefill and in the engine; K = 0 turns media off.

- **Rule.** Set K to at least `forward_chunks` times the most media items (images, video segments) one
  `chunk_size` window of a prompt can overlap. The engine rejects a request with a window over K, and below the rule
  holds a request's chunks back to a later forward.
- **Cap.** The metadata must fit one H2D socket page: 4 bytes plus 44 bytes per ref after the chunk records. The
  runner refuses a K above `media_refs_capacity(forward_chunks, page_bytes)` at start.
- **Example.** Kimi K3.1 runs four 2,560-token chunks per forward. At the encoder's default limit of 10 images per
  request, images need K = 4 x 10 = 40. The 10,240 B page holds up to 231 refs.
- **GLM-5.4.** `glm54_mtp_kv_share_media.json` is the production manifest with K = 40, Kimi's, at one 5,120-token
  chunk per forward: the encoder's 10 images a request need K = 10, and the 2,688 B page holds up to 60. Media
  turns the M-RoPE offset on, so the engine also needs `prefill_rope_offset`.

## Model nuances

### MiniMax-M3

- Images only.
- Encoder on one chip (`1x1`), no fabric, no trace. A new token count compiles on first use, so `load` warms
  `warmup_sizes` (default 672x672 and 560x756).
- Resize is `smart_resize` (bicubic, antialiased).
- Expansion: image start, N x `image_token_index`, image end.
- Prefill embedding is 2D (vocab sharded over SP, `by_position=False`); `M3_EMBED_SHARD_VOCAB=0` switches to 1D.
- `hidden` 6144; at most 576 tokens (6.75 MiB stored) per image.
- No traced splice (`supports_traced_media` unset): media runs need `PREFILL_USE_TRACE=0`.

### Kimi K3 / K3.1

- Images and video.
- MoonViT-V2 on a `1x4` Blackhole ring with ring attention. Every item is padded to the shortest of 16 lengths,
  1,024 to 73,728 patch rows, that serves its frame count (1 for an image, up to 4 for a video segment) and holds it,
  and replays that length's encoder trace, then its small merge-and-project trace of the frame count.
- Image resize is the processor's own (not `smart_resize`), with black padding to a multiple of 28 and alpha
  composited onto a chessboard in `prepare_image`.
- Video sampling is up to 8 frames a second and at most 640 frames, grouped in fours; each frame is resized at a
  quarter of an image's patch limit.
- Image expansion tokenizes the processor's image prompt, which states the image's width and height before the
  resize, with N `<|media_pad|>` in place of its one pad. The image placeholder is `media_placeholder_token_id`
  (`<|media_pad|>`).
- Video expansion: the first segment opens with `<|media_begin|>video WxH<|media_content|>`, each segment has its
  start time and N `<|media_pad|>`, and the last closes with `<|media_end|>`. The video placeholder is
  `<|media_content|>`; rows go on `<|media_pad|>` (`embedding_token_ids`).
- The constructor needs the tokenizer files from `weights_path` or `$KIMI_K3_HF_MODEL`.
- Prefill embedding is 1D (`by_position=True`), and the splice reads values with `media_rows`.
- `hidden` 7168; up to 16,830 tokens (230 MiB stored) per image.
- K3 and K3.1 share the media module and the splice; only K3.1 splices under trace.

### GLM-5.4

- Images only.
- GLM-5.3-Flash's vision tower with a 6144 output (`GLM54Media`, `models/demos/glm53_flash/multimodal/media.py`) on one
  chip, no fabric, no trace. `load` compiles every padded call size.
- Resize is `Glm5NextImageProcessor.resize`, padded to a multiple of 28.
- Expansion: N x `<|image|>` (also the placeholder), between the template's `<|begin_of_image|>` and `<|end_of_image|>`.
- The stored value's header holds the image's token grid ([Stored value](#stored-value)).
- Prefill embedding is 1D (`by_position=True`).
- `hidden` 6144; up to 8,000 tokens (94 MiB stored) per image.
- Traced splice at one chunk per forward.
- With MTP, the MTP layer keeps the token embeddings at image positions ([MTP](#media-refs-in-prefill)).

## Testing

Each model has host tests that need no device and device tests for the encoder and the splice. A new model adds the
whole set, including an encoder check on real images and a merge check against Hugging Face.

| Check | What it catches | MiniMax-M3 | Kimi K3 / K3.1 |
|---|---|---|---|
| Preprocess and expansion vs HF | A resize, sampling, padding or prompt that differs from the processor | `models/demos/minimax_m3/tests/unit/test_vision_preprocess_vs_hf.py`, `test_vision_media.py` (`test_prepare_matches_hf`) | `models/experimental/kimi_k3_moonvit_v2/tests/test_image_prep.py`, `test_video_prep.py`, `test_media.py` (`test_prepare_image_matches_hf`, `test_expansion_matches_hf_prompt`, `test_video_expansion`) |
| Module contract, host | Output-buffer checks, stub encode, pickling, `load`/`close` order, no ttnn import when preparing | `test_vision_media.py` | `test_media.py` |
| Encoder vs reference, device | Numerics of each module and the whole tower | `models/demos/minimax_m3/tests/unit/test_vision_*_vs_ref.py` | `models/experimental/kimi_k3_moonvit_v2/tests/test_vision_*.py`, `test_full_size.py` |
| Encoder on real images, device | Real-checkpoint accuracy on real inputs | `models/demos/minimax_m3/tests/test_vision_accuracy.py` | none |
| Media module on device | `load`, `encode`, `close` as the service calls them | `test_vision_encoder_vs_ref.py` (`test_vision_media_load_and_encode`) | `test_media_encoder.py` (`test_encode_video` for video) |
| Splice plan, host | Each row lands where the packed layout puts its token; the manifest's K fits | `models/demos/common/prefill/tests/test_media_embedding.py` | same, and `models/demos/deepseek_v3_d_p/tests/kimi_k3/test_media_splice_host.py` |
| Refs over H2D | The refs the engine writes reach the runtime as sent | n/a | `models/demos/deepseek_v3_d_p/tests/kimi_k3/test_media_refs_h2d.py` |
| Splice on device | Bit-exact post-splice embeddings; failed chunks; warm-up leaves nothing to compile | `models/demos/minimax_m3/tests/unit/test_media_splice_vs_ref.py` | `models/demos/deepseek_v3_d_p/tests/kimi_k3/test_media_splice.py`, `test_media_splice_4x4.py` (failed chunks and warm-up are host tests in `test_media_splice_host.py`) |
| Traced splice | Traced replays match eager across media item counts and text-only forwards | n/a | `test_media_splice_traced.py`; `test_k31_prefill_packed.py` (`test_k31_packed_traced_media_matches_eager`, `test_k31_single_chunk_traced_media_matches_eager`, `test_k31_single_chunk_traced_video_matches_eager`) |
| Merge parity vs HF | Spliced embeddings equal HF's merge of text and media features | `test_media_splice_vs_ref.py` (`test_post_splice_vs_hf`) | none |
| Store reader | Mooncake reads, ranges, key transform | `models/common/multimedia_store/tests/` | same |

For a run through the prefill runner without an encoder, start the runner with `PREFILL_MEDIA_STUB_EMBEDDINGS=1` and
the test producer (`models/demos/common/prefill/runners/prefill_producer.py`) with `PREFILL_PRODUCER_MEDIA` (synthetic
media items at `start:num_tokens` positions, keyed by `stub_media_key`). The end-to-end check is a media
eval through a full deployment (Kimi K3.1 signs off on OCRBench and MMMU-Pro).

Note: the media CI jobs are in four files in `tests/pipeline_reorg/`. `models_unit_tests.yaml` has the media
embedding store, Kimi-K3.1's one-card and Galaxy splice jobs, MiniMax-M3's splice and vision jobs, and GLM-5.4's media
module job. `blaze_models_prefill_tests.yaml` has Kimi-K3.1's 4x4-stage media job (`test_media_splice_4x4.py`, the
traced `-k 4x4` cases and `test_media_refs_h2d.py`), MoonViT's device tests on the real checkpoint, MiniMax-M3's SC1
runner job with media refs, and GLM-5.4's Galaxy media cases and vision tower. `ops_unit_tests.yaml` has the splice
plan host test (`test_media_embedding.py`) and GLM-5.4's M-RoPE and media host tests, and `blackhole_e2e_tests.yaml`
has GLM-5.4's LoudBox splice job (`test_glm54_media_splice.py`). Add the new model's tests to the same files.
