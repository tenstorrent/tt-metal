# ttnn.bringup.ds41.topk_large_indices

Made for and tested with deepseek_v41_flash_d_p only (no other model calls it; one that needs it copies it).

## Origin
copied from the legacy flat fork `ttnn/ttnn/bringup/topk_large_indices` @ `d952ddb31f348a667ebccbcef8b75817431e4ecb`. Entered as: a copy to extend. Moved by DS.2 (the legacy folder deleted), cleaned to what deepseek_v41_flash_d_p calls (CHANGELOG.md).

## What it does
Fork of `ttnn.experimental.topk_large_indices` (`ttnn/cpp/ttnn/operations/experimental/topk_large_indices`): main's
files @ `05a10441d31` plus a thin diff (IX.4, CHANGELOG): the k largest values' indices per row of a bf16 ROW_MAJOR
tensor, uint32, descending (Blackhole only). Main's #68623 two-level selection (`block_max_tensor`: the caller's 32-key
block maxima, e.g. indexer_score's `block_max_output`; `two_level_cutover`) is main's; the fork lets it run for any k up
to 2048 (main: k in (1024, 2048]): a two-level program selects at K' 2048 and returns the first k ranks of its exact top
2048 (`selection_k`), and for k <= 512 narrows it (TK.1): 512 blocks selected, their 16,384 keys sorted at K' 512 (the
kernels' geometry from the define TOPK_TWO_LEVEL_CHUNK_KEYS, the program's K'; physical widths [16416, 524288]). It runs main's own top-k LLK (`api/compute/experimental/topk_xl.h`, tt-llk `ckernel_sfpu_topk_xl*.h`:
the row split across MATH and PACK and across core pairs, fused macros at K' 1024 / 2048, #63538's fused join) and
adds the K' 512 port of the split segmented body: k 512 rows longer than one fused segment (32 x 512) take the fused
segmented body split across MATH and PACK, as K' 2048 does (upstream: Classic). The one LLK routine main hard-wires to
K 2048 (the later segment's result move) is the fork's `device/kernels/topk_segment_move.h` for K 512 (K 2048 calls
main's). The kernel also resets SFPU_CONTROL at its end (DS41-416). The stock op and the stock LLK are untouched.

## Consider it instead of
`ttnn.experimental.topk_large_indices` on Blackhole, any k: the same results (the k largest values, uint32 ids,
-inf -> 0xFFFFFFFF), 1.3-2.4x faster at DeepSeek-V4.1's index top-k shapes.

## Options
As the source (`topk_large_indices_nanobind.cpp`): `topk_large_indices(input, *, k, valid_length=None,
valid_length_tensor=None, valid_length_offset=0, subdevice_id=None, sub_core_grid=None, valid_end_tensor=None,
dram_read_noc=None, block_max_tensor=None, two_level_cutover=0)`. `block_max_tensor` / `two_level_cutover` are main's
(#68623; the fork: any k <= 2048). No fork-only option: the fork has no other user, so the changes are its behaviour.

Precision only: none (exact selection).

## Ties
The same values as the stock op, position by position (`tests/unit/test_stock_identity.py`: randn, 16-level tied,
causal -inf tails, re-index -inf blocks; 8x4 and 2x2 shapes up to 1M keys). Ids differ only between keys of equal bf16
score. Since the P1.6c sync (#63538) a row of at most 32 chunks split over a core pair is joined fused and lists its
tied ids as one core does (DeepSeek-V4.1 tests/test_topk_resync.py: every row of identical tied values gives the same
ids); k 2048 is then bit-identical to the stock op at every tested shape. k 512 rows past 32 chunks take the fork's
own body (stock: Classic), whose tie order is its own (MATH / PACK and core-pair split): every such row lists ids in
another order than the stock op.

## Measured
One p150b, device kernel time, stock -> fork (`tests/ttnn/unit_tests/operations/ds41_topk/test_profile_topk.py`):
| call (rows x width, k) | stock us | fork us |
|---|---|---|
| 2x2 index top-k 512 x 27648, 512 | 596 | 337 |
| 2x2 index top-k 512 x 55296, 512 | 1190 | 675 |
| 8x4 index top-k 160 x 262144, 512 | 2256 | 954 |
| 2x2 candidate blocks 512 x 6912, 2048 | 182 | 138 |
| 8x4 candidate blocks 160 x 32768, 2048 | 279 | 166 |
| 512 x 16384, 512 (one segment) | 256 | 196 |

Galaxy 8x4 per chip (one p150b of the Galaxy, `models/demos/deepseek_v41_flash_d_p/tt/perf_topk_op.py`, median of 5
after a warm call), DeepSeek-V4.1 P.13:
| call (rows x width, k) | stock us | fork us |
|---|---|---|
| index r2 160 x 28160, 512 (ladder last chunk, layers 2 / 8 / 14) | 244 | 110 |
| candidate blocks 160 x 7040, 2048 (layer 20) | 76 | 51 |
| index r1 160 x 56320, 512 (layers 20 / 24 / 28 / 32 / 36) | 486 | 219 |
| index r2 160 x 522240, 512 (1M) | 4491 | 1901 |
| candidate blocks 160 x 130560, 2048 (1M) | 1098 | 581 |
| index r1 160 x 1044480, 512 (1M) | 9240 | 3909 |
DeepSeek-V4.1 scaled 2x2, 8 layers, chunk 53248 -> 55296 (`test_profile.py`, INDEX_TOPK_OP stock -> fork): device
56.12 -> 54.43 ms a chunk (-3.0 %), the indexers 11.3 -> 9.7 ms; wall unchanged (stock 84.7 / 78.8, fork 82.3 / 79.2 ms,
host-bound). Accuracy: the 4 indexer component tests and the 8 whole-block swap tests identical to the stock op, line
for line; ladder rung last: layer errors within 0.001 of the stock op's (tied bf16 scores pick other ids), s4096 and
s55296 (27 chunks) pass.

Two-level at k 512 (TK.1, Galaxy 8x4, DeepSeek-V4.1's index top-k, 256 rows a chip, capacity 524288 keys, sync wall
a call, median of 7; `models/demos/deepseek_v41_flash_d_p/tests/perf/test_mw1_probe.py`): narrow program 0.24 ms at
69632 keys (131k positions), 0.44 ms at 516096 keys (1M); the K' 2048 program 0.63 / 0.81 (IX.4); PB.BM's chain
(top-512 blocks, block_gather, top-512, block_keys) 0.52 / 0.65; the plain top-k 0.52 / 3.30.

## Limits
- As the source: Blackhole only, bf16 ROW_MAJOR input, k 16-2048 (a multiple of 16).
- Source tests (`tests/source.yaml`, the stock nightly file, 154): 150 pass on the fork. The 4 others are upstream's
  own changes in the carried commits: 2 production perf bands (the op is faster; upstream re-baselined them) and 2
  program-cache counts (one program per row-split class now). Upstream's updated file
  (`tests/unit/test_upstream_split.py`, 194) passes.

## How to call
```python
ids = ttnn.bringup.ds41.topk_large_indices(scores, k=512, valid_length=kv_len)  # [1, 1, S, T] bf16 RM -> [1, 1, S, 512] uint32
```
Tests: `tests/unit/` (one card), `tests/source.yaml` (`fork_source --fork ds41/topk_large_indices`), the model cases
`tests/test_topk_large_indices.py` (`cases.py`, random inputs, determinism).

## Used by
deepseek_v41_flash_d_p (DS41-151): the indexers' top-k (`tt/indexer.py`, setting INDEX_TOPK_OP), and the block path's
two-level top-k at k 512 (`TtIndexer.block_topk`, INDEXER_BLOCK_SELECT / INDEXER_BLOCK_TOPK=two_level, TK.1).

## History
CHANGELOG.md
