# Prefill and KV cache (gemma-4-12B-it, p300, mesh 1x2, TP=2)

Files: `tt/prefill.py` (PrefillModel, prefill_forward, host_logits), `tt/kv_cache.py` (paged cache, vLLM groups),
`tests/test_prefill.py` (layers / chain / logits / chunked / timing / build), `tests/vllm_tables.py` (block tables
built by vLLM 0.32's own KV managers), `tests/probe_prefill_ops.py` (op probes), `tests/make_selfref.py` (CPU fp32
reference of a 2000-token text), `tests/ref_quant.py` (CPU: fp32 model with emulated bfp8 weights / bf16 matmuls).
Weight cache: `/home/ttuser/bringup-gemma4-12b-p300/ttcache/prefill/` (14 GB, both chips; 48 layers + embedding +
rope tables load in ~1 min).

## API

```python
from models.autoports.google_gemma_4_12b_it.tt import prefill as P, kv_cache as KV
cache = KV.allocate(mesh, N)                     # or KV.allocate_from_plugin_specs(mesh, per_layer_specs)
k, v, block_size = KV.layer_to_cache(cache, i)   # cache.layer(i) -> LayerCache(k, v, block_size, group, tensor_idx)
pm = P.PrefillModel(mesh)                        # loads all 48 layers (bfp8), embedding, rope tables
h = pm.prefill_forward(tokens, start_pos, end_pos, page_tables_per_layer, cache)
# tokens [B, T] int (history from position 0, T >= end), start_pos[i]/end_pos[i] python ints: compute positions
# [start, end) of row i; page_tables_per_layer: list of 48 torch int [B(+pad), W] (vLLM's per-layer block tables).
# returns ttnn [Bpad, 3840] bf16 TILE (Bpad = B rounded up to 32, pad rows zero), replicated on both chips:
# the hidden state BEFORE the final norm of each row's last token (end-1).
logits = P.host_logits(hidden_rows_torch)        # test helper: rmsnorm, x @ [lm_head(c0) | lm_head(c1)], softcap 30
```

Rows are processed one after another, each in chunks of `chunk` (default 4096) tokens; any length up to
`max_pos - 8192` (default max_pos 270336, i.e. 262144 + a chunk) works; positions are absolute.

## KV cache layout (exactly as the lead specified; decode must match)

- vLLM HMA groups: 5 sliding groups of 8 layers (block 64) + 1 global group (the 8 global layers, block 256). Sliding
  layers in model order, split into groups of 8 by stride (group i = layers[i::5], as vLLM does); layer j of a group has tensor_idx j (`kv_cache.vllm_layer_groups`;
  checked against the plugin's `per_layer_specs` tensor_idx when given).
- Per device: for t in 0..7 one sliding K and one V `[N, 4, 64, 256]` bfloat8_b shared by the 5 sliding layers with
  tensor_idx t (chip c holds kv heads 4c..4c+3); each global layer its own K and V `[N, 1, 256, 512]` bfloat8_b (same
  content on both chips). N = blocks of the shared pool; 3.34 MB per block per device (sliding 1.11 MB + global 2.23 MB).
- Contents: K = rope(k_norm(k)) (HF rotate_half, `weights.rope_tables`; global rope rotates 64 of 256 pairs),
  V = RMSNorm-without-weight(v) (global: of the k projection). Written by `paged_fill_cache` from bf16 -> bfp8
  typecast (`ttnn.typecast`), i.e. round-to-nearest bfp8 of the bf16 values.
- Block 0 (vLLM's null block) is never meaningful: prefill WRITES finite junk into it (the padding rows of a chunk
  whose table entries are 0) and reads it only at masked (out-of-window) positions. Decode must not assume block 0 is
  zero. Padding rows also land in the tail of the row's own last partial block (positions >= end); decode overwrites
  them as it advances.
- Memory note for the lead: a block id is used by exactly one group, but every block id has storage in all 8 sliding
  and all 8 global tensors, so ~2x of the pool is never used (a 262144-token request needs ~1750 blocks = 5.8 GB/device;
  the bytes actually addressed are ~3.1 GB). Equal per-device page bytes would allow one buffer per tensor_idx
  (`paged_cache_geometry` / `block_size`+`num_kv_heads` view overrides exist in the ops); not needed to run.

## Sliding page tables: the answer

Built with vLLM 0.32's own `BlockPool` + `SlidingWindowManager`/`FullAttentionManager`, driven as the scheduler does
(per chunk: `remove_skipped_blocks(num_computed)` then `allocate_new_blocks`): **sliding tables use the ABSOLUTE block
index (pos // 64); blocks entirely before `num_computed - 1023` are replaced by the null block 0; tables are NOT
truncated to window/block entries, and freed blocks are reused immediately for the next chunk.** Example (window 1024,
chunks 0-2048, 2048-4096): `[0]*16 + [17..32] + [16, 15, ...]`. So absolute addressing is right and
`cache_position_modulo` is not needed. Verified on device: continuation with these tables is bit-identical to one-shot
(test 3 below, prefixes 1100 / 2601 > window, unaligned).

Caveat in the plugin (from code, not run): `model_runner.max_num_blocks_per_req = min(cdiv(max_model_len, 64),
kv_cache_config.num_blocks)` and `block_tables_for_rows` slices every group's table to that width. With HMA the pool
can be smaller than max_model_len/64 (262144 needs only ~1750 blocks but 4096 sliding columns), which would cut the
sliding tables and lose the live blocks of positions >= 64*N. prefill_forward raises a ValueError when a needed column
is missing. Fix: size the pool >= max_model_len/64 blocks (13.7 GB/device at 262144 with this layout) or drop the clamp
for sliding groups in the plugin.

## Design

Per layer and chip (residual x [1,1,S,3840] bf16, replicated):
1. `qkv = minimal_matmul(x, Wqkv)` - input-norm gamma folded into W, its 1/rms dropped (q/k/v norms are scale-free).
   Global layers use `[Wq | Wk | Wk]` so `nlp_create_qkv_heads(num_kv_heads=1)` yields k and the V source.
2. `rms_norm` q (q_norm weight), k (k_norm weight), v (no weight); `rotary_embedding_hf` on q, k with cos/sin rows
   [a, a+S) sliced from device tables (`weights.rope_tables`, bf16, sized max_pos).
3. `paged_fill_cache` K and V (bfp8) from the first new block; see "unaligned starts".
4. `chunked_scaled_dot_product_attention` over the paged cache (scale 1.0). Sliding: `sliding_window_size=1024` on a
   RE-BASED page table: keys below a-1023 are never visible, so the table starts at block (a-1024)/64 and
   chunk_start = min(a, 1024). Without this the op reads the whole prefix (measured: 13.5 ms at prefix 16384 vs
   2.5 ms at 2048 for a 2048 chunk); with it sliding cost is independent of the prefix. Global: full table (fixed
   width max_pos/256), chunk_start = a.
5. `nlp_concat_heads`, `minimal_matmul(Wo)`, `ttnn.all_reduce` (Linear), `rms_norm(post_attn_norm)`, residual add.
6. `rms_norm` without weight (pre-ff gamma folded into gate/up), gate `minimal_matmul` with fused GELU_TANH, up
   `minimal_matmul`, `mul`, down `minimal_matmul`, `all_reduce`, `rms_norm(post_ff_norm)`, add, `* layer_scalar`.

Chunks start at multiples of 256 (global block, multiple of the SDPA q/k chunks). A row whose start is not aligned
recomputes up to 255 "dummy" rows before it in the first chunk (their tokens are known); their outputs are dropped and
their K/V are NOT written: the first cache block is spliced (`where` of the block's cached rows [a_l, start) with the
new rows) and filled from that block on. bfp8 shares exponents per 16 values of ONE token row, so re-packing cached
rows is exact. Chunk lengths are padded to buckets (256, 512, 1024, 1536, 2048, 3072, 4096) to bound the number of
compiled programs; page tables are padded to fixed widths.

Configs: matmul weights bfloat8_b, `minimal_matmul` default blocks (8x8x8, 2x2 subblocks), HiFi2, fp32 dest acc,
packer L1 acc. SDPA HiFi2, fp32 dest acc, exp_approx off, sliding q128/k256, global q128/k128 (q256 does not fit L1
at hd 512). Norms and rope HiFi4 fp32 dest. Embedding on device (`ttnn.embedding`, table = bf16 embedding x bf16 62.0
as HF bf16; the fp32 reference uses sqrt(3840) = 61.97).

## Accuracy

Reference: fp32 CPU (`reference/ref_model.py`). Texts: `selfref_2000` (2000 tokens of python + markdown,
`tests/make_selfref.py`, crosses the window) until the goldens exist; goldens: see below.

Per layer (golden input -> layer, 48 layers, `test_prefill.py layers --text selfref_2000`): output PCC 0.99930-0.99999
(layer 10, whose layer_scalar output nearly cancels, is the minimum), least-squares gain 0.9982-1.0017, row PCC
min >= 0.9986; the layer's own update (out - in): PCC >= 0.9995, gain 0.996-1.006, relL2 0.3-3.3%. Split prefill (1100
+ 900, unaligned, across the window) gives identical numbers.

Full 48 layers, logits KL(fp32 || TT) and top-1 on selfref_2000 (teacher forced, all 2000 positions):

| config | KL mean | KL p95 | top-1 |
|---|---|---|---|
| **TT default: bfp8 weights, HiFi2, bf16 residual, fp32-dest SDPA** | 0.247 | 0.88 | 0.887 |
| TT, same + fp32 residual | 0.245 | 1.02 | 0.881 |
| TT, LoFi matmuls | 0.468 | 2.24 | 0.827 |
| TT, streaming SDPA (fp32 dest off) + fp32 residual | 0.372 | 1.76 | 0.842 |
| TT, bf16 weights, fp32 residual, HiFi2 | 0.141 | 0.41 | 0.919 |
| TT, bf16 weights, fp32 residual, HiFi4 | 0.192 | 0.74 | 0.898 |
| CPU fp32 activations, emulated bfp8 weights (all matmuls) | 0.264 | 1.13 | 0.886 |
| CPU fp32, bfp8 only MLP weights | 0.185 | 0.64 | 0.906 |
| CPU fp32, bfp8 only attention weights | 0.128 | 0.58 | 0.909 |
| CPU bf16 matmul inputs/outputs, bf16 weights (HF-bf16-like) | 0.063 | 0.11 | 0.951 |

Reading: this text is very precision-sensitive (even HF-bf16-like rounding gives KL 0.063; hf_validation measured
0.007 on a chat text), and run-to-run differences of ~0.05 are noise of this sensitivity. The TT prefill matches the
fp32 model with the same bfp8 weights (0.247 vs 0.264): the error is the bfp8 weight quantization itself, not the
TT path. bf16 weights roughly halve it. Decision for the lead (DRAM/decode speed vs accuracy): bfp8 for attention
only costs about half of all-bfp8; MLP weights matter more. LoFi doubles the KL: rejected.

Chunked continuation == one-shot (`test_prefill.py chunked --len 3000`, vLLM-built tables, chunk 4096 and 1024): splits
[(0,1100),(1100,2601),(2601,3000)], [(0,2048),(2048,3000)], [(0,2997),(2997,2999),(2999,3000)]: the last-token hidden
state is bit-identical to a one-shot prefill of the same prefix at every segment end (KL 0, max diff 0), including
prefixes beyond the window and unaligned starts.

## Speed

`test_prefill.py timing --lens 128,4096,32768,262144 --suffix 512`: a prompt is fed as vLLM does, in scheduler steps of
8192 tokens (each a prefill_forward call with a growing start; chunk 4096 inside). FPU floor from
`scripts/roofline.py` (busiest chip, HiFi2 = 32 cycles/tile, 110 cores, 1.35 GHz). AICLK read with tt-smi during the
run: 1350 MHz at short runs, 1140-1330 MHz under sustained load (32768: 1170-1300, 262144: 1137-1175).

| prompt | time | tok/s | FPU floor HiFi2 | FPU util | 512-token suffix at that start |
|---|---|---|---|---|---|
| 128 | 0.088 s | 1451 | 0.005 s (DRAM floor: 5.8 GB weights / 512 GB/s = 11 ms) | 0.05 (0.13 vs DRAM) | 0.164 s |
| 4096 | 0.568 s | 7207 | 0.155 s | 0.27 | 0.149 s |
| 32768 | 5.98 s | 5478 | 1.443 s | 0.24 | 0.255 s |
| 262144 | 160 s | 1638 | 24.5 s (28.8 s at the measured 1150 MHz) | 0.15 | 1.24 s |

Per part, one 4096-token prompt (48 layers; `--parts` synchronizes at part boundaries: 0.643 s total vs 0.569 s
unsynchronized), FPU floor of the part at HiFi2 / 1.35 GHz / 110 cores:

| part | measured | FPU floor | util |
|---|---|---|---|
| gate+up matmuls (gelu_tanh fused into gate) | 148 ms | 76.3 ms | 0.52 |
| down matmul | 55 ms | 38.1 ms | 0.69 |
| qkv matmul sliding / global | 36 / 8 ms | 16.9 / 4.2 ms | 0.47 / 0.52 |
| o matmul sliding / global | 23 / 10 ms | 8.5 / 3.4 ms | 0.37 / 0.34 |
| SDPA sliding (40 layers) | 79 ms | 4.0 ms | 0.05 |
| SDPA global (8 layers) | 23 ms | 3.6 ms | 0.16 |
| all-reduces (2 per layer, 31 MB each, Ethernet) | 94 ms | - | ~40 GB/s per all-reduce |
| heads + q/k/v norms + rope | 46 ms | - (eltwise) | |
| post norms, pre-ff norm, residual adds, layer_scalar | 71 ms | - | |
| gelu*up multiply | 30 ms | - | |
| K/V typecast + paged_fill_cache | 17 ms | - | |

At 32768 (8 chunks): global SDPA 1.33 s of 6.9 s (floor 0.23 s, util 0.17), gate+up 1.25 s, sliding SDPA 0.92 s
(constant per chunk thanks to the re-based table), down 0.48 s, all-reduces 0.85 s. At 262144 the global SDPA grows
quadratically and is ~3/4 of the time.

## Open issues / next steps

1. Global-layer attention dominates long prompts (262144: ~124 of 160 s). The paged chunked SDPA op re-reads K/V for
   each of the 8 q heads of the single KV head and each 128-row q chunk (no K/V chains in chunked mode; q256 does not fit
   L1 at hd 512): ~12% FPU utilization. Measured alternative: plain non-causal flash SDPA with stats over a gathered
   contiguous prefix (GQA chains on) is 1.5-1.8x faster (20-25 ms vs 37 ms for a 4096 chunk at prefix 28672) but needs
   per-prefix-length programs, a gather and LSE merges; not done. The real fix is in the op (read each K/V chunk once
   for all q heads of a KV head in chunked mode).
2. The streaming SDPA kernel (fp32 dest off) is 4x faster on sliding layers (window-narrowed K loop: 0.57 vs 2.4 ms per
   4096 chunk) but its accuracy is visibly worse (table); an fp32-dest streaming path would give the speed.
3. Short prompts are dispatch bound (~1200 ops per 128-token prefill, 88 ms): trace capture per bucket needs the
   chunk start as a device tensor (`chunk_start_idx_tensor`) and persistent table/rope inputs.
4. Separate ops leave ~45% of the 4096 time outside matmuls and attention: all-reduces (~110 ms per 4096 chunk,
   2 x 31 MB per layer at ~40 GB/s), norms/eltwise. Fused prefill layers (or matmul + reduce-scatter fusion) are the
   remaining lever; matmul block configs were within +-10% of the defaults (probe `mmsweep`).
5. The plugin table-width clamp (above) must be resolved before serving 262144.
