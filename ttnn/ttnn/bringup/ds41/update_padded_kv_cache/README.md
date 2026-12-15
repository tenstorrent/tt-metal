# ttnn.bringup.ds41.update_padded_kv_cache

Made for and tested with deepseek_v41_flash_d_p only (no other model calls it; one that needs it copies it).

## Origin
copied from the legacy flat fork `ttnn/ttnn/bringup/update_padded_kv_cache` @ `d952ddb31f348a667ebccbcef8b75817431e4ecb`. Entered as: a copy to extend. Moved by DS.2 (the legacy folder deleted), cleaned to what deepseek_v41_flash_d_p calls (CHANGELOG.md).

## What it does
Fork of `ttnn.experimental.deepseek_prefill.update_padded_kv_cache`. Adds one thing: on the ROW_MAJOR copy path (no
RoPE / scales inputs) a chip's written stripe (input_seq / tp) and the cache depth need only be whole rows, not whole
32-row tiles, so a TP-deduped ROW_MAJOR cache can take stripes such as 80 rows (a ratio-2 compressed cache, 640 tokens
a mesh row over 4 columns). Everything else is the stock op: since FK.1 main's files at `05a10441d31` (fork_op.py's
rewrite) + the fork's deltas (one program for the whole mesh, #64703; #67064's shared headers
kv_cache_linearization.hpp / kv_cache_metadata.hpp / chip_table_mesh_workload.hpp and `local_cache_offset` in
cache_dataflow_helpers.hpp; a plain copy into an FP8 cache also takes UINT8 rows). Main's `read_padded_kv_cache`
(#67064, the read mirror) is carried unchanged as `ttnn.bringup.ds41.read_padded_kv_cache` so the folder stays main +
deltas; deepseek_v41_flash_d_p does not call it.

## Consider it instead of
`ttnn.experimental.deepseek_prefill.update_padded_kv_cache`, when a TP-deduped ROW_MAJOR cache's per-chip stripe or
depth is not a multiple of 32 rows.

## Options
- `max_grid` (ttnn.CoreCoord, default None) on `ttnn.bringup.ds41.update_padded_kv_cache` (scalar and tensor / metadata forms): the op's cores inside that rectangle of the grid (FIX.15, a Galaxy's 110-core cap: 11 x 10); default the whole grid.
None (the relaxed check applies to ROW_MAJOR copy calls only; calls the stock op accepts run the same program).
- The tensor form's input row window (`input_row_offset` / `input_rows`, upstream's) also with `tp_axis` (PB.GAP;
  plain page copy only, as upstream's): window vs slice bit-identical on the 8x4 (CHANGELOG PB.GAP).

- Option targets (PF.4): `ttnn.bringup.ds41.update_padded_kv_cache_targets(cache, input, slots, kv_actual_globals,
  valid_globals, input_row_offsets, input_rows, layer_idx, num_layers, cluster_axis, tp_axis=None, max_grid=None)`:
  n windowed scalar-form writes into one cache in ONE program (the same bytes); per-target values are runtime args,
  only n is in the program key; distinct slots; plain page copy only. Core map: as the single form (the work split of
  one target's rows over the max_grid rectangle, each core loops the targets; no matmul).

## Measured
Validation-only changes; kernels as upstream. tests/unit/test_row_stripes.py: 8x4 exact vs torch. After the d8954a394ca
sync (P1.5a): 8x4 host 20.6 us a cached call (one program for the mesh); deepseek_v41_flash_d_p tests/test_upkv_resync.py.

- Option targets (PF.4, 8x4, deepseek_v41_flash_d_p packed chunks): served writes 32 / 40 / 64 calls 0.18 / 0.21 /
  0.34 ms -> 9 / 9 / 13 calls 0.07 / 0.09 / 0.14 ms a chunk (4 x 2k / 4 x 1792s / 8 x 1k), the same bytes (the
  model's results/PF.4_report.md).

## Limits
- The input seq stays a multiple of 32; the valid_global clamp still rounds to 32 page-rows (as the stock op).
- Row stripes are unit-tested at window-aligned chunk starts (scalar and metadata paths, valid clamp) on 8x4 only;
  non-aligned starts with row stripes run only in the model (DeepSeek-V4.1 contract tests).
- Source tests: not runnable on this tree (deepseek_v3_d_p tests conftest import error, see CHANGELOG).

## How to call
As the stock op: `ttnn.bringup.ds41.update_padded_kv_cache(cache, input, slot, kv_actual, valid_global=valid,
layer_idx=l, num_layers=L, cluster_axis=0, tp_axis=1)`; see tests/unit/test_row_stripes.py.

## Used by
deepseek_v41_flash_d_p (W.1): tt/compressor.py TtServedRows (compressed caches), tt/attention.py (window cache);
PB.GAP: TtServedRows._write_lanes_window (the input row window with tp_axis, packed chunks); PF.4:
TtServedRows._write_lanes_multi (option targets, PACKED_SEG_WRITES=multi).

## History
CHANGELOG.md
