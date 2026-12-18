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

## KV cache
- One ttnn tensor per (layer, K|V): shape `[num_blocks, kv_heads, block_size, head_dim]`, dtype bfloat8_b, DRAM,
  tile layout. `num_blocks` and `block_size` per KV group come from the plugin's `per_layer_specs` (hybrid groups:
  `get_kv_cache_spec` returns FullAttentionSpec for full layers, SlidingWindowSpec(window 1024) for sliding layers).
- `Gemma4Core.allocate_kv_cache(per_layer_specs) -> list[(K, V)]` indexed by layer.
- Page tables: one per group (`full`, `sliding`), torch int32 `[rows, max_blocks]` on the host side; for decode the
  generator owns persistent device copies (see below).

## Prefill
`Gemma4Core.prefill(tokens, starts, ends, page_tables, kv) -> ttnn.Tensor`
- `tokens`: torch int32 `[rows, S]`, row r computes `tokens[r, starts[r]:ends[r]]` at absolute positions
  `starts[r]..ends[r]-1` (prefix-cache hits and chunked continuations arrive with `starts[r] > 0`; the cache already
  holds positions below `starts[r]`).
- `page_tables`: dict `{"full": torch int32 [rows, nb_full], "sliding": torch int32 [rows, nb_sliding]}`.
- returns device logits of the last computed token of each row, `[rows_padded_to_32, 262144]` bf16 (softcapped),
  rows beyond `rows` are garbage. The generator reads back or samples from them.

## Decode (traced, token in → token out)
The core creates persistent device inputs once, `Gemma4Core.decode_inputs(max_batch)` returning a dict:
- `tokens`: uint32 `[1, 32]` (row r = user r; rows ≥ B ignored)
- `positions`: int32 `[32]` (absolute position of the token being written this step; -1 = inactive row)
- `page_table_full`: int32 `[32, nb_full]`, `page_table_sliding`: int32 `[32, nb_sliding]`
`Gemma4Core.decode_step(kv, B) -> ttnn.Tensor` logits `[32, 262144]` bf16 on device, softcapped. It issues only device
work, never reads or writes the host, allocates the same buffers every call (trace-capturable), and does not advance
positions. The generator's traced step is: `decode_step` → device sampler → write sampled tokens into
`tokens` → `positions += 1` (on device, inactive rows stay -1). Host updates between steps go only through
`ttnn.copy_host_to_device_tensor` into these persistent tensors, and only when they changed.

## Weights and dtypes
The core loads `model.language_model.*` from the pinned snapshot (`HF_HOME`, revision 43c9d014). Weight dtypes and
math fidelity are the core's choice, recorded in REPORT.md.
