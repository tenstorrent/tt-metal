# Core / generator interface (google/gemma-4-12B-it, one Blackhole chip)

Two layers of code meet here:

- **Core** (`tt/core.py`, class `Gemma4Core`): weights, fused decode-layer programs, prefill, LM head. Owned by the
  model-kernel work.
- **Generator** (`tt/generator.py`) and **vLLM adapter** (`tt/generator_vllm.py`): traces, device sampler, page
  tables, KV allocation through the plugin, async decode. Owned by the serving work. Until the fused core exists, a
  stand-in core (`tests/standin_core.py`, a test fixture only, never served) implements the same interface.

## Model facts the interface depends on
- 48 layers. Layer `i` is `full` when `i % 6 == 5` (8 layers), else `sliding` (40 layers, window 1024).
- sliding: 8 KV heads × head_dim 256, K and V cached separately.
- full: 1 KV head × head_dim 512; K and V are different tensors (V = RMSNorm-without-scale of the raw K projection,
  K = RoPE(k_norm(raw K))), so both are cached.
- vocab 262144, tied embedding / LM head, final logit softcap 30 (`30*tanh(x/30)`), applied by the core.
- Max context 262144. Decode batch up to 16 (bucket sizes the generator declares; the core accepts any B ≤ 16 padded to
  its internal row count).

## KV cache (what vLLM's hybrid groups actually give; `tt/kv_layout.py`)
- The adapter returns FullAttentionSpec(1×512) for full layers and SlidingWindowSpec(8×256, window 1024) for sliding
  layers at `--block-size 32`. vLLM 0.32 makes the page sizes equal by raising the full layers' block size ×4: the full
  group runs at **128 tokens per block**, the sliding groups at **32**. Layers form **6 groups of 8**: one full group
  (layers 5, 11, …, 47) and five sliding groups (sliding layers in order, 8 per group). Each group has **its own page
  table** (`page_tables_per_layer`; layers of one group share it). Sliding tables use absolute logical block indices;
  blocks that left the window are replaced by the null block 0.
- Physical memory: **8 shared buffers** (`tensor_idx` 0..7), buffer j shared by the j-th layer of every group, one
  block pool of `num_blocks` blocks for all groups (one block = 1,114,112 bytes over all 8 K+V buffers in bfp8).
- `KVLayout` (`kv_layout.layout_from_per_layer_specs`, or `standalone_layout(num_blocks, max_len)` without vLLM)
  carries `num_blocks`, `groups` (kind, block_size, layers, table_width = cdiv(max_len, block_size)), `layer_group`,
  `tensor_idx`.
- `Gemma4Core.allocate_kv_cache(layout) -> list[(K, V)]` indexed by layer. `kv_layout.allocate_shared_kv` allocates
  one K and one V buffer per `tensor_idx` in the sliding geometry `[num_blocks, 8, 32, 256]` bfp8 (zeroed) and gives
  full layers a metadata-only view `[num_blocks, 1, 128, 512]` of the same buffer (64 tiles per block in both views).
  Paged ops on full layers take the view; ops that need the geometry pass `paged_cache_geometry` / `block_size`.
- Page tables reach the core as a **list indexed by group** (`layout.groups[g]`), never by kind.

## Prefill
`Gemma4Core.prefill(tokens, starts, ends, page_tables, kv) -> ttnn.Tensor`
- `tokens`: torch int `[rows, S]`, row r computes `tokens[r, starts[r]:ends[r]]` at absolute positions
  `starts[r]..ends[r]-1` (prefix-cache hits, chunked continuations and preemption resumes arrive with `starts[r] > 0`,
  not necessarily block aligned; the cache already holds positions below `starts[r]`).
- `page_tables`: list per group of torch int32 `[rows, W_g]` (W_g may be narrower than `table_width`).
- returns device logits of the last computed token of each row, `[1, 1, 32, 262144]` bf16 (softcapped), rows beyond
  `rows` are don't-care. The generator samples from them on device or reads them back.
- Optional `Gemma4Core.warmup_prefill(kv)`: compiles every prefill program (all chunk shapes it can use), so no
  program is compiled after the decode traces are captured. Without it, the first prefill of a new shape after capture
  makes the generator release and recapture the decode traces (counted as `prefill_cache_misses`).

## Decode (traced, token in → token out)
The core creates persistent device inputs once, `Gemma4Core.decode_inputs(max_batch)` returning a dict:
- `tokens`: uint32 `[1, 1, 1, 32]` row-major DRAM (row r = user r) — the sampler writes its output here in place
- `positions`: int32 `[32]` row-major (absolute position of the token written this step; -1 = inactive row: no cache
  write, output ignored)
- `page_tables`: list per group of int32 `[32, table_width_g]` row-major
`Gemma4Core.decode_step(kv, B, out) -> out`: writes logits `[1, 1, 32, 262144]` bf16, softcapped, into `out` (a
persistent buffer the generator allocates before any capture, shared by every bucket's trace; return `out`). It issues only
device work, never reads or writes the host, allocates the same buffers every call (trace-capturable), and does not
advance positions. B is a bucket (1, 2, 4, 8, 16 by default, `core.decode_buckets` may override); rows ≥ B are
inactive. The generator captures, per bucket, a model trace (`decode_step`, then `positions += 1` skipping -1), and one
sampler trace over `out` (top-k ≤ 64 / top-p / temperature sampler writing `tokens`, seeds += 1). Host writes between steps go
only through `ttnn.copy_host_to_device_tensor` into these persistent tensors, and only when commanded (reload) or
changed (page tables, compared per group).
- `Gemma4Core.WEIGHT_DRAM_BYTES` (or `weight_dram_bytes()`): DRAM the core keeps besides KV, used by the adapter to
  size the KV pool.

## Weights and dtypes
The core loads `model.language_model.*` from the pinned snapshot (`HF_HOME`, revision 43c9d014). Weight dtypes and
math fidelity are the core's choice, recorded in REPORT.md.
