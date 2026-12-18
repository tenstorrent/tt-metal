# Adding multimedia input to a model

This is what a model team builds in tt-metal to serve multimedia input (images today, video later) for a new model,
and which existing code to copy. Two models serve multimedia today, both images only: MiniMax-M3 and Kimi K3 / K3.1.
Kimi's media module also has a video path, which the encoder service does not call yet ([Video](#video)).
The serving side (frontend, adapter, engine, encoder service) lives outside tt-metal; this page describes only what
it expects from tt-metal.

## How a multimedia item reaches the model

A multimedia item (one image, for example) becomes N embedding rows before prefill reaches its positions. Prefill
overwrites the N placeholder positions of the prompt with those rows, and decode only reads the KV cache, so decode
never sees multimedia.

1. **Expand.** The encoder service decodes the multimedia item and calls the model's media module
   (`prepare_image`, then `expansion`). The adapter replaces the item's one placeholder token in the
   prompt with the returned token runs, so the engine budgets, bills and hashes the expanded length.
2. **Encode.** When the prefill worker asks for it (by default on demand, after the engine admits the request), the
   service calls `encode` on its own chips and writes the item's stored value (a header, then N bf16 rows) into the
   media embedding store (Mooncake), under a 32-byte media key.
3. **Splice.** The engine sends prefill each forward's media refs (`MediaRef`: chunk index, `[start_pos, end_pos)` and
   media key). The first prefill rank fetches the values, lays out the rows for its chips and writes them over the
   token embeddings at those positions, before the first layer.

The tt-metal pieces are the media module (steps 1 and 2) and the splice (step 3). The code shared by every model:

| Path | What it is |
|---|---|
| `models/common/multimedia_store/` | `EmbeddingReader` (`reader.py`), the Mooncake reader (`mooncake_store.py`) and its `PREFILL_MEDIA_STORE_*` config (`config.py`) |
| `models/demos/common/prefill/media/` (this folder) | `fetch_media`, `image_rows`, `media_rows` and `report_failed` (`fetch.py`); `plan_media_splice` (`plan.py`); `MediaSpliceBuffers` and `splice_media` (`splice.py`); `StubEmbeddingReader` (`stub_reader.py`) and `stub_media_key` (`stub_keys.py`) |
| `models/demos/common/prefill/prefill_chunk.py` | `MediaRef`, its H2D metadata layout and `validate_media_refs` |
| `models/demos/common/prefill/docs/ADDING_A_PREFILL_MODEL.md` | The prefill adapter and runtime interfaces the splice plugs into |

## The media protocol

The encoder service loads a media module by import path (`--module package.module:Class`), builds it from the
checkpoint's `config.json` and calls only the members below. tt-metal has no shared base class: a module satisfies
the contract structurally, as `MiniMaxM3Media` and `KimiK3Media` do.

```python
class MyModelMedia:
    placeholder_token_ids: dict[str, int]  # {"image": id}: the token the chat template renders once per item
    device_params: dict                    # how the service opens the mesh (see below)

    def __init__(self, hf_config: dict, weights_path: str | None = None): ...
        # weights_path is passed only if the constructor declares it (needed to find a tokenizer, for example)

    # Thread-safe, no device, no ttnn import. Called on the service's prepare threads.
    def prepare_image(self, image: PIL.Image.Image) -> Item: ...        # the decoded image, alpha included
    def expansion(self, item: Item) -> list[tuple[int, int]]: ...       # (token_id, count) runs for the placeholder
    def stored_nbytes(self, item: Item) -> int: ...                     # size of the value encode writes

    # Not thread-safe: the service calls these from one thread per worker process.
    def load(self, mesh_device, weights_path: str, kind: str, options: dict) -> None: ...
    def encode(self, items: list[Item], out: list[memoryview]) -> None: ...
    def close(self) -> None: ...
```

- `prepare_image` checks and resizes one image exactly as the Hugging Face processor does, and returns an item that
  holds what `encode` needs (resized uint8 pixels and the token grid, as `K3Image` does). It gets the PIL image in its
  decoded mode, alpha included, so it can match the processor for every mode (Kimi composites alpha onto a
  chessboard); the service closes the image when `prepare_image` returns, so copy anything the item needs. The item
  must pickle, since the front process sends it to an encode worker over a Unix socket. A `ValueError` is a 400 for
  that request.
- `expansion` returns the runs that replace the item's placeholder in the prompt. The general rule is: embedding rows
  sit on the placeholder token, one row per position (a video's rows sit on a separate token; see [Video](#video)). Each
  maximal block of the placeholder token (`placeholder_token_ids["image"]` for an image) in the runs carries rows; every
  other token (begin and end markers, a size string) carries none and is embedded from its token id. An image has one
  block, for example MiniMax-M3's `[(start, 1), (placeholder, N), (end, 1)]`. End the runs with a token that carries no
  row (an end marker): the engine refuses a media span on the last prompt position, so a multimedia item at the end of a
  prompt would otherwise be rejected.
- `stored_nbytes(item)` is the size in bytes of the item's stored value. The service allocates an output buffer of
  exactly that size for `encode` to write into, and later stores it as one value.
- `load` builds the encoder on a mesh the service opened with `device_params`, and should compile or capture
  everything it can, since the service serves only after `load` returns. With `options["stub_embeddings"]`, `load`
  touches no device and `encode` writes seeded stand-in rows: the encoder service's tests run that way, and so does a
  deployment brought up without encoder chips.
- `encode` gets one output buffer per item (`out[i]` for `items[i]`): a writable, C-contiguous `memoryview` of
  `stored_nbytes(item)` bytes, and writes the item's stored value into it. Check every buffer's size and layout before
  writing anything, and free device tensors on failure (both modules clear the failed frames).
- `close` frees what `load` built. The mesh is the service's: leave it open.

`device_params` is how the service opens the mesh: it sets `fabric_config`, if present, with
`ttnn.set_fabric_config`, then passes the open arguments (`trace_region_size`, for example) to
`ttnn.open_mesh_device`.

Note: the module never computes the media key. The service keys a source by the SHA-256 of its bytes (the base64 text
of a data URI, or the downloaded bytes of a URL). So preparing and `encode` must be deterministic in the source bytes
and the deployment's options; anything else that changes the rows (a per-request sampling choice, say) would have to
go into the key.

### Stored value

Each model owns its stored-value module, `format.py`, written by `encode` and read by prefill. Both models on `main`
use the same layout: a 16-byte header (`uint8` media-kind index, 15 pad bytes so rows stay 16-byte aligned), then
N rows of `hidden` bf16 values. Prefill gets N from the ref (`end_pos - start_pos`) and checks the value against it.

```python
# models/demos/minimax_m3/multimodal/format.py, models/experimental/kimi_k3_moonvit_v2/service/format.py
class Header:                                   # Header("image").write(buf); Header.read(buf).kind == "image"
    kind: str
def stored_nbytes(n_tokens: int, hidden: int) -> int: ...   # 16 + n_tokens * hidden * 2
def embeddings(buf: memoryview, hidden: int) -> np.ndarray: ...  # [n_tokens, hidden] uint16 view after the header
```

The prefill side (`image_rows` and `media_rows` in `fetch.py`) and `StubEmbeddingReader` use exactly these three
names, so a new model's `format.py` must provide them with the same meaning, even if its header differs.

## Media refs in prefill

With `PREFILL_MEDIA_MAX_REFS` = K > 0 (the same on every rank and in the engine; adapters get it as
`PrefillRunParams.media_max_refs`), the first rank's H2D metadata continues after the chunk records with a ref count
and up to K `MediaRef(chunk_index, start_pos, end_pos, media_key)` records (layout in `prefill_chunk.py`). The D2D,
D2H and indices records keep their sizes.

- **Validate.** The runner decodes the refs and checks them with `validate_media_refs`: each overlaps a non-empty
  chunk of the forward, and they come in chunk order, then position order, without overlaps. A runtime may rely on
  that order.
- **Pass.** The runner gives them to the first rank's runtime as `media_refs=`: the forward's refs to
  `prefill_forward`, or each chunk's own refs, renumbered to `chunk_index=0`, to `prefill_chunk`. It passes the
  keyword only when there are refs.
- **Positions.** `start_pos` and `end_pos` are absolute prompt positions of the chunk's request (its KV-cache
  positions). A ref names the whole item even when only part of it falls in the chunk, so an item that spans several
  chunks has a ref in each, and the runtime replaces only the positions inside its own chunk.
- **Refusals.** The runner refuses K > 0 for an adapter without `supports_media`, together with `PREFILL_MTP_LEVELS > 0`
  or `PREFILL_DFLASH=1`, above what one H2D socket page holds, and with a first stage on more than one host
  (`PREFILL_STAGE_HOSTS`): each host of that stage would decide on its own which chunks' media failed (#68209). With
  `PREFILL_USE_TRACE=1` it also needs `supports_traced_media` (step 6 below).

## Integration steps

1. **Encoder.** Port the model's media encoder (for an image, the vision tower and projector) to ttnn, checked
   module by module against the Hugging Face reference with seeded random weights, then whole against the
   checkpoint. Output: bf16 `[N, hidden]` rows, where `hidden` is the language model's embedding width. Copy from
   `TtMiniMaxM3VisionEncoder` (`models/demos/minimax_m3/multimodal/encoder.py`: `from_weights_path`, `forward`,
   `read_embeddings`) for a one-chip encoder, or `TT_MoonViT_Vision_Model`
   (`models/experimental/kimi_k3_moonvit_v2/tt/vision_model.py`, with `tt/trace.py` and `tt/device_input.py`) for a
   multi-chip encoder that pads every item to one shape and replays one trace.
2. **Preprocess.** For each media kind the model takes, match the Hugging Face processor bit for bit, size limits
   included. Put the limits in the kind's prepare method (`prepare_image` for an image) so an item the encoder cannot
   take is a 400, not a failed encode. Keep the item in the compact form the source arrives in and leave the float
   work (normalization, patchify) to `encode`, so the item stays small. For an image, matching the processor means
   the resize rule, interpolation, padding and what the model does with non-RGB input, and the item holds uint8
   pixels: copy `KimiK3Media.prepare_image` and `resize_image`
   (`models/experimental/kimi_k3_moonvit_v2/tt/image_prep.py`), which resize the image in its own mode as the
   processor does.
3. **Expansion.** Reproduce the processor's prompt for one multimedia item and return it as runs with one placeholder
   block. The frontend renders one placeholder token per item, and `expansion` returns everything that replaces it,
   the processor's markers included. If that prompt depends on the item (Kimi states an image's width and height),
   tokenize it in `expansion` with the model's tokenizer, loaded once in the constructor. Copy
   `MiniMaxM3Media.expansion` (fixed markers) or `KimiK3Media.expansion` with `KimiTokenizer` and `tokenizer_source`
   (`models/experimental/kimi_k3_moonvit_v2/service/media.py`).
4. **Media module.** Wrap steps 1 to 3 in the class above, with `format.py` beside it. Copy `MiniMaxM3Media` or
   `KimiK3Media` whole: their `load`, `encode` and `close` already handle the output-buffer checks, the stub option,
   a second `load`, and freeing device tensors on failure (`_clear_frames`). Import ttnn only in `load`, `encode` and
   `device_params`: the service's front process runs `prepare_image` and `expansion` without it.
5. **Prefill splice.** On the prefill adapter (`models/demos/common/prefill/docs/ADDING_A_PREFILL_MODEL.md` covers
   the rest of the adapter), set `supports_media = True` and open the reader in `build_runtime` on
   the first rank when `params.media_max_refs > 0`: `MooncakeEmbeddingReader.open` when
   `MediaEmbeddingStoreConfig.from_env()` returns a config, else `StubEmbeddingReader(media_format, hidden)` when
   `PREFILL_MEDIA_STUB_EMBEDDINGS=1`, else refuse; close it if the build fails. Copy
   `MiniMaxM3PrefillAdapter.build_runtime` (`models/demos/minimax_m3/tt/runners/adapters/minimax_m3.py`) or
   `KimiK3Adapter._open_media_reader` (`models/demos/deepseek_v3_d_p/tt/runners/adapters/kimi_k3.py`). In the
   runtime, take `media_refs` in `prefill_forward` / `prefill_chunk` on the first rank and, right after the token
   embedding:
   - **Fetch.** `fetch_media(reader, refs, image_rows(media_format, hidden), sink, failures)`: one batched fetch per
     forward. A chunk whose value cannot be served (missing, refused by the decoder, or the wrong size) is dropped
     from the splice and returned as failed; a store outage that fails the whole batch fails every chunk with media.
     `image_rows` takes only image values; `media_rows` takes any kind the model's `Header.read` accepts (Kimi uses it
     for images and video segments).
   - **Plan.** `plan_media_splice(refs, chunks, rows_of, sp, chunk_size // sp, by_position)`. Pick `by_position`
     from the embedding's sharding: `False` when the vocabulary is sharded over SP and a reduce-scatter sums the
     lookup (MiniMax-M3's default 2D embedding), `True` when every SP rank holds the full vocabulary and looks up
     only its own positions (Kimi, on `models/demos/deepseek_v3_d_p/tt/tt_parallel_embedding.py`).
   - **Splice.** Allocate `MediaSpliceBuffers` once, `refill(plan)` per forward, then `splice_media(emb, buffers)`.
   - **Report.** `report_failed(chunks, failed, sink, failures)` after the refill, so a bad multimedia item fails
     its own request (`chunk_failed`) and the rest of the forward runs. The `chunk_failed` rule (on a rank that
     reports the chunk's layers, no later than that rank's last layer of it, and every layer still reported) is in
     `ADDING_A_PREFILL_MODEL.md`, after the sink interface. With host layer acks the runtime passes its layer sink as
     the failure sink (MiniMax-M3's `tt_prefill_runtime.py` does); only with `PREFILL_LAYER_ACK_D2H=1`, where there is
     no layer sink, does it need `set_chunk_failure_sink`.
   - **Warm.** In `compile`, run the splice once on zero rows under a stub key. The buffers' shapes depend only on the
     forward's size, so serving never compiles it again.

   Copy `TtPrefillRuntime._media_splice` and `_warm_media` (`models/demos/minimax_m3/tt/tt_prefill_runtime.py`, called
   from `TtParallelEmbedding.forward` in `models/demos/minimax_m3/tt/parallel_embedding.py`), or `KimiMediaSplice`
   (`models/demos/deepseek_v3_d_p/tt/kimi_k3/media_splice.py`) with `TtKimiK3Transformer._splice_media` and
   `warm_media` (`models/demos/deepseek_v3_d_p/tt/kimi_k3/transformer.py`).
6. **Traced splice** (only if prefill serves traced). The fetch, plan and refill run on the host before the replay
   and stay out of the trace. The model's traced forward captures `splice_media` after its token embedding, over
   buffers allocated before capture at the forward's full size, and a forward without multimedia clears `is_img`
   instead of using a second trace. The runner allows media with `PREFILL_USE_TRACE=1` only for an adapter with
   `supports_traced_media = True` and `PREFILL_LAYER_ACK_D2H=1`, packed or at one chunk per forward.
   - **Packed.** The runner passes the forward's chunk metadata without the refs as `metadata_msg`, in its
     pre-allocated record (`_ack_metadata`).
   - **One chunk per forward.** The first rank receives the chunk record followed by the refs; the runtime copies the
     leading record on device (`_leading_record` in `models/demos/deepseek_v3_d_p/tt/tt_prefill_runtime.py`). A
     `prefill_chunk` call with refs also needs the host `slot_id`, `actual_start` and `actual_end` of that record:
     the bounds place the rows, and a failed fetch is reported against that slot. A text-only replay reads all three
     from the device metadata.

   Copy `TtKimiK3Runtime._enable_traced_media`, `prefill_forward`, `prefill_chunk` and `_stage_traced_media`
   (`models/demos/deepseek_v3_d_p/tt/kimi_k3/runtime.py`), `KimiMediaSplice.stage`, and `supports_traced_media` on
   `KimiK31Adapter` (`models/demos/deepseek_v3_d_p/tt/runners/adapters/kimi_k3_1.py`).
7. **Configs.** Set `PREFILL_MEDIA_MAX_REFS` (below) in the model's media manifest, and the `PREFILL_MEDIA_STORE_*`
   variables (`models/common/multimedia_store/config.py`) on the first rank's host. `PREFILL_MEDIA_STORE_BYTES` is
   the size of this host's store segment (default 1 GiB; 0 for pull mode, where the host holds nothing and reads
   every value from another host). It bounds how many values the host holds at once: a MiniMax-M3 value is at most
   6.75 MiB, a Kimi value up to 230 MiB (four of the largest Kimi images fill the default). The default is for
   bring-up; the deployment sets the real size. Values read from another host also need a read buffer on top of the
   segment: it grows to the distinct values one forward reads remotely (whole values, not only the rows it splices),
   up to 230 MiB per Kimi image; with the default `rdma` protocol it is pinned, so it counts against `ulimit -l`. Copy
   `models/demos/deepseek_v3_d_p/tt/runners/manifests/kimi_k3_1_media.json`.
8. **Tests.** See [Testing](#testing).

### Sizing `max_media_refs`

K, the most media refs one forward carries ([Media refs in prefill](#media-refs-in-prefill)), is a deployment
choice; K = 0 turns media off.

- **Rule.** K should be at least `forward_chunks` times the most multimedia items one `chunk_size` window of a prompt
  can overlap. The engine rejects a request with a window over K, and below the rule it holds a request's chunks back to
  a later forward, which delays its first token.
- **Cap.** The metadata must fit one H2D socket page: 4 bytes plus 44 bytes per ref after the chunk records. The
  runner refuses a K above `media_refs_capacity(forward_chunks, page_bytes)` at start.
- **Example.** Kimi K3.1 runs four 2,560-token chunks per forward. For images alone, the encoder's default limit of
  10 images per request gives K = 4 x 10 = 40. Its manifest sets K = 160 for video: the fullest chunk of the
  smallest segments the service takes (64 rows each, plus their timestamps) overlaps 37 of them, 148 for four chunks
  (`test_media_manifest_serves_the_longest_video_of_the_smallest_served_segments`). 160 refs take 7,100 B of the
  10,240 B page, which holds up to 231.

## Model nuances

| Model | How it differs | Notes |
|---|---|---|
| MiniMax-M3 | Encoder on one chip (`1x1`), no fabric, no trace; a new token count compiles on first use, so `load` warms `warmup_sizes` (default 672x672 and 560x756). Resize is `smart_resize` (bicubic, antialiased). It predates `prepare_image` and implements the older `prepare(kind, rgb)`, which takes the image already converted to RGB; a new model should not. Expansion: image start, N x `image_token_index`, image end. Prefill embedding is 2D (vocab sharded over SP, `by_position=False`); `M3_EMBED_SHARD_VOCAB=0` switches to 1D. | `hidden` 6144; at most 576 tokens (6.75 MiB stored) per image. No traced splice (`supports_traced_media` unset), so media runs need `PREFILL_USE_TRACE=0`. |
| Kimi K3 / K3.1 | MoonViT-V2 on a `1x4` Blackhole ring with ring attention; every item is padded to 73,728 patch rows so one encoder trace serves every size, followed by one small merge-and-project trace per frame count (1 for an image, up to 4 for a video segment). Resize is the processor's own (not `smart_resize`), black padding to a multiple of 28, alpha composited onto a chessboard in `prepare_image`. Expansion tokenizes the processor's image prompt, which states the image's width and height before the resize, with N `<\|media_pad\|>` in place of its one pad; the placeholder is `media_placeholder_token_id`. The constructor needs the tokenizer files from `weights_path` or `$KIMI_K3_HF_MODEL`. Prefill embedding is 1D (`by_position=True`). | `hidden` 7168; up to 16,830 tokens (230 MiB stored) per image. K3 and K3.1 share the media module and the splice; only K3.1 splices under trace. |

## Testing

Each model has host tests that need no device and device tests for the encoder and the splice. MiniMax-M3 also
checks the spliced embeddings against Hugging Face's merge; Kimi does not yet. A new model should add the whole set.

| Check | What it catches | MiniMax-M3 | Kimi K3 / K3.1 |
|---|---|---|---|
| Preprocess and expansion vs HF | A resize, padding or prompt that differs from the processor | `models/demos/minimax_m3/tests/unit/test_vision_preprocess_vs_hf.py`, `test_vision_media.py` (`test_prepare_matches_hf`) | `models/experimental/kimi_k3_moonvit_v2/tests/test_image_prep.py`, `test_media.py` (`test_prepare_matches_hf`, `test_prepare_image_matches_hf`, `test_expansion_matches_hf_prompt`) |
| Module contract, host | Output-buffer checks, stub encode, pickling, `load`/`close` order, no ttnn import when preparing | `test_vision_media.py` | `test_media.py` |
| Encoder vs reference, device | Numerics of each module and the whole tower | `models/demos/minimax_m3/tests/unit/test_vision_*_vs_ref.py` | `models/experimental/kimi_k3_moonvit_v2/tests/test_vision_*.py`, `test_full_size.py` |
| Media module on device | `load`, `encode`, `close` as the service calls them | `test_vision_encoder_vs_ref.py` (`test_vision_media_load_and_encode`) | `test_media_encoder.py` |
| Splice plan, host | Each row lands where the packed layout puts its token | `models/demos/common/prefill/tests/test_media_embedding.py` | same, and `models/demos/deepseek_v3_d_p/tests/kimi_k3/test_media_splice_host.py` |
| Splice on device | Bit-exact post-splice embeddings; failed chunks; warm-up leaves nothing to compile | `models/demos/minimax_m3/tests/unit/test_media_splice_vs_ref.py` | `models/demos/deepseek_v3_d_p/tests/kimi_k3/test_media_splice.py`, `test_media_splice_4x4.py` (failed chunks and warm-up are host tests in `test_media_splice_host.py`) |
| Traced splice | Traced replays match eager across multimedia item counts and text-only forwards | n/a | `test_media_splice_traced.py`; `test_k31_prefill_packed.py` (`test_k31_packed_traced_media_matches_eager`) |
| Merge parity vs HF | Spliced embeddings equal HF's merge of text and multimedia features | `test_media_splice_vs_ref.py` (`test_post_splice_vs_hf`) | not yet |
| Store reader | Mooncake reads, ranges, key transform | `models/common/multimedia_store/tests/` | same |

For a run through the prefill runner without an encoder, start the runner with `PREFILL_MEDIA_STUB_EMBEDDINGS=1` and
the test producer (`models/demos/common/prefill/runners/prefill_producer.py`) with `PREFILL_PRODUCER_MEDIA` (synthetic
multimedia items at `start:num_tokens` positions, keyed by `stub_media_key`). The encoder service's own tests serve
each module with stub embeddings and no chip, so a new module must work with `stub_embeddings` alone. The end-to-end
check is a multimedia eval through a full deployment (Kimi K3.1 signs off on OCRBench and MMMU-Pro).

Note: the media CI jobs are in `tests/pipeline_reorg/models_unit_tests.yaml` (the media embedding store, Kimi-K3.1's
one-card and Galaxy splice jobs, MiniMax-M3's splice and vision jobs), and MoonViT's device tests on the real
checkpoint are in `tests/pipeline_reorg/blaze_models_prefill_tests.yaml`. Add the new model's tests to the same
files.

## Video

Kimi's media module on `main` implements video
([#68533](https://github.com/tenstorrent/tt-metal/pull/68533)); the encoder service does not call these members yet,
so no deployment serves video today. The shape it takes, from `KimiK3Media`
(`models/experimental/kimi_k3_moonvit_v2/service/media.py`):

- **Plan.** `plan_video(info)` gets the `VideoInfo` the service measured (`models/common/video_info.py`: frame
  count, average frame rate, displayed size) and returns the segments: which source frames are sampled and how they
  group, up to 4 frames each for Kimi. It decodes nothing.
- **Prepare.** `prepare_video_segment(frames, segment)` gets one segment's decoded frames and returns a picklable
  item, the video counterpart of `prepare_image`.
- **Expand.** `expansion(segment)` takes the segment itself, not its item. The frontend renders one slot token per
  video (`placeholder_token_ids["video"]`, `<|media_content|>` for Kimi), and the rows sit on
  `embedding_token_ids["video"]` (`<|media_pad|>`, the image's token too), so the slot and the row token differ.
- **Store.** Each segment is its own item and its own stored value, under its own key, with a `Header("video")`.
  Prefill reads it with `media_rows`, and one video becomes one ref per segment in the chunks it spans.

This replaces the earlier plan of one value holding several blocks (`stored_row_layout`), which no tt-metal module
implements. The video tests are in `models/experimental/kimi_k3_moonvit_v2/tests/` (`test_video_prep.py`,
`test_media.py`, `test_media_encoder.py`) and
`models/demos/deepseek_v3_d_p/tests/kimi_k3/test_k31_prefill_packed.py`
(`test_k31_single_chunk_traced_video_matches_eager`). This page will cover the protocol for video once the service
calls it.
