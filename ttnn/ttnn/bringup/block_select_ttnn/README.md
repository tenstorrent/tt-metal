# ttnn.bringup.block_gather / block_keys / block_max_bf16 (block_select_ttnn)

## What it does
Since NC.6 (2026-11-28) the three entries are native C++ ops `ttnn.block_gather`, `ttnn.block_keys`,
`ttnn.block_max_bf16` (ttnn/cpp/ttnn/operations/<op>; same kernels, cores and arguments; program cache on shapes /
memory configs / grid, a hit rewrites the addresses and n; bit-identical, device equal; host a warm call at the model's
shapes on the 8x4: gather 122 -> 30 us, keys 87 -> 31 us, strip transpose 63 -> 21 us, fold 152 -> 32 us;
models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/results/NC.6_layer.md). The pre-port Python prepared
route (`generic/`) was deleted by P1.8 (prepared-program mechanism removed); "prepared program" below describes it.
The data-movement steps of an EXACT block pre-selected top-k (deepseek_v41_flash_d_p PB.BM, INDEXER_BLOCK_SELECT):
per row, the top-K blocks of B adjacent scores by block max, then the top-k keys over only those blocks' scores. The
two top-k's are `ttnn.bringup.topk_large_indices`; these ops do the rest:

- `block_max_bf16(block_max, *, factor=1, n=None, n_tensor=None, output_tensor=None, memory_config=None,
  max_grid=None)`: [.., R, NI] fp32 ROW_MAJOR (bf16 values widened, e.g. `ring_indexer_score_dsa`'s `block_max_out`)
  -> [.., R, NI / factor] bf16 ROW_MAJOR, column b = max of input columns [b factor, (b + 1) factor), exact. Only the
  first `n` output columns (rounded up to 8) are written: `n` is a runtime value (a prepared-program value slot) or
  `n_tensor` ([1] uint32 a device, read on the device). Both RISCs of every core, double-buffered reads.
- `block_max_bf16(block_max, *, strip_major=True, n=None, n_tensor=None, output_tensor=None, ...)` (PB.FBM): block_max
  [.., S, NB * 32] bf16 ROW_MAJOR, strip-major (`ring_indexer_score_dsa(block_max_compute=True)`'s output: row s =
  query strip s, block b's 32 row values at [32 b, 32 b + 32)) -> [.., 32 S, NB] bf16 ROW_MAJOR (each strip
  transposed, exact copies), the first `n` blocks (rounded up to 8). Work units of 128 blocks of a strip (one 8 KiB
  read, 32 row writes) over both RISCs of every core, double-buffered. NB a multiple of 8.
- `block_gather(scores, ids, *, block, output_tensor=None, memory_config=None, max_grid=None)`: scores [.., R, W]
  bf16 ROW_MAJOR + block ids [.., R, K] uint32 ROW_MAJOR -> [.., R, K block] bf16 ROW_MAJOR, row r =
  scores[r, ids[r, j] block + o] at j block + o; an id >= W / block (0xFFFFFFFF) gives block x -inf. One 64-byte DRAM
  read a block (Blackhole's DRAM read alignment; block 32 reads straight into the output row); work units of K / 4
  blocks of a row (ids at 64-byte aligned offsets) over both RISCs of every core.
- `block_keys(pos, ids, *, block, width, output_tensor=None, memory_config=None, max_grid=None)`: pos [.., R, KP]
  uint32 (positions in block_gather's row, e.g. its top-k) + the ids it read -> key ids ids[pos / block] block +
  pos % block (0xFFFFFFFF where pos is none or its block was).

Every program is built once per (shapes, memory configs, block, grid) and dispatched prepared (ttnn.bringup
.prepare_program / run_prepared: addresses patched; no value enters a cache key). Rows split over the cores by common
runtime args (no per-core args).

## Consider it instead of
- `ttnn.gather` on long ROW_MAJOR rows: its kernel keeps each core's whole input row in L1 (a 1M-key bf16 row is
  2 MiB) and reads it once a core.
- `ttnn.typecast` of a ROW_MAJOR fp32 tensor (on a capped grid: tilize + typecast + untilize) and strided
  `ttnn.slice` + `ttnn.maximum` folds of block maxes.

## Options
`max_grid`: the cores' rectangle (0, 0) .. (max_grid - 1) (a gather-hide region's compute sub-device, the Galaxy's
matmul grid); default the device's grid. Precision only: none (exact data selection).

## Measured
Galaxy 8x4, one chip's shape, 256 rows (DeepSeek-V4.1 chunk 8192), random bf16 scores with causal -inf tails,
pipelined (8 calls between syncs), `tests/perf/test_block_select_probe.py` of the model:
| T keys | plain top-k 512 | block 8 chain | block 32 chain | block_max_bf16 (x4) | block_gather (32) |
|---|---|---|---|---|---|
| 69632 | 0.47 ms | 1.47 | 1.33 | 0.13 | 0.30 |
| 512000 | 3.21 ms | 1.44 | 1.00 | 0.40 | 0.34 |
Sets of the block chain vs the plain top-k: equal up to ties at the 512th value on every row (0 mismatches).
MB.6, 160 rows (chunk 5120), block 32, the same probe (each step timed alone; these Python-built ops are host-launch
bound there, ~0.1-0.25 ms a call, so read them as upper bounds): plain top-k 0.24 / 0.51 / 1.00 / 1.95 ms at T 51200 /
131072 / 262144 / 512000; block_max_bf16 0.11-0.27, block_gather 0.24-0.29, block_keys 0.23-0.27, 0 mismatch rows.
In the model (MB.6, 8x4 single 5120, 3 index layers, profiled): at 514560 keys the indexer 17.57 -> 14.08 ms (fold
0.75, top-k's 0.48, gather 0.38), chunk device -3.8 ms.
(block_gather was 0.41 / 0.44 ms with one RISC a core and whole rows a unit.) In the model (8x4 ladder, single 8192 at
1024000, 3 index layers): the plain top-k 9.40 ms -> fold 1.17 + top-k's 0.74 + gather 1.11 (one-RISC gather).

## Limits
- ROW_MAJOR DRAM interleaved tensors, one page a row; block a power of two <= 32 dividing W (a multiple of 32).
- block_max_bf16: the inputs must be bf16 values widened to fp32 (it keeps the high halves); NI a multiple of 8 x
  factor; factor <= 16.
- Data-movement RISC-V work: block_gather ~K reads a row, block_max_bf16 one compare a value.

## How to call
```python
bm = ttnn.bringup.block_max_bf16(block_max_fp32, factor=4, n=kv_len // 32)
ids = ttnn.bringup.topk_large_indices(bm, k=512, valid_length=kv_len // 32)
g = ttnn.bringup.block_gather(scores, ids, block=32)
keys = ttnn.bringup.block_keys(ttnn.bringup.topk_large_indices(g, k=512), ids, block=32, width=scores.shape[-1])
```
Tests: `tests/unit/test_block_select.py` (`check_block_select`, also run by the model's probe on the resident mesh).

## Used by
deepseek_v41_flash_d_p PB.BM: `tt/indexer.py` TtIndexer.block_topk (INDEXER_BLOCK_SELECT), single and glued packed
paths (batching branch); MB.6: the single-request path of model_bringup (chunk 5120, INDEXER_BLOCK_SELECT_MIN 131072
keys re-measured there; MB.8 re-measured it with the compute maxes).
PB.FBM / MB.8: `block_max_bf16(strip_major=True)` on the score's compute-kernel maxes (INDEXER_BMAX_COMPUTE=on).

## History
CHANGELOG.md
