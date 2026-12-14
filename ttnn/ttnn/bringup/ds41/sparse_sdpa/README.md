# ttnn.bringup.ds41.sparse_sdpa

Made for and tested with deepseek_v41_flash_d_p only (no other model calls it; one that needs it copies it).

## Origin
Copied from the legacy flat fork `ttnn/ttnn/bringup/sdpa` (it stays for glm53 and xing40) by DS.3: only sparse_sdpa
(and its kv-lanes device op) of the SDPA family. Synced to main's `ttnn/cpp/ttnn/operations/transformer/sdpa` sparse
SDPA @ `05a10441d31` by SP.1 (#67681, #67925, #68789, #68547 and the cleanups #67593, #68630, #65815; CHANGELOG.md).

## What it does
`ttnn.bringup.ds41.sparse_sdpa` = main's `ttnn.transformer.sparse_sdpa` (sparse MLA prefill: softmax(Q Kᵀ scale) V
over each query's indexed keys, dual-NoC K gather, split first-Q fetch, split-K, KV staging of hot blocks in free L1,
BF16 row-major output) plus:
- `kv_format=SparseKVFormat.ROW_BFP4` + `kv_window=w`: K / V of the top-k part from 320 B bfloat4_b row records
  (`ttnn.bringup.ds41.ckv_bfp4`), gathered by NoC reads into a row-major block the unpacker turns into bfloat4_b tiles;
  the first k_chunk (the window) from a separate bf16 tensor, or from 576 B bfloat8_b row records / 32-row blocks read
  the same way. The index row is `[window k_chunk | top-k]`, each part with its own sentinel tail. The records are one
  more format of main's KV staging (a record = a kv page = a staged slot): main's sampler (the top-k part of the first
  tokens), planner, cost model, copy and per-pick table decide and serve them as for scaled-FP8 kv (SP.2).
- `kv_format=SparseKVFormat.ROW_BFP8`: a window-only layer, kv = the bfloat8_b records (TOPK == k_chunk).
- `kv_format=SparseKVFormat.BF16` + `kv_window=w` (KV_WINDOW): bf16 history rows after a bf16 window, the same
  `[window | top-k]` lists; bit-identical to the plain BF16 path on one `[window; history]` table.
- `max_grid`: the worker grid cut to the rectangle (0, 0) .. (max_grid.x - 1, max_grid.y - 1) (a Galaxy matmul op's
  110-core cap, FIX.15): passed to main's op as its `sub_core_grids` (the host API; the same program).
- `kv_staging=False`: the plan stages no KV, any format (an A/B switch, SP.2).
- `kv_lanes` / `kv_lane_of_chip` / `kv_lane_map_runtime`: one kv tensor a device (packed prefill lanes): one program a
  device, the device's lane tensor bound by the override; with `kv_lane_map_runtime` the lane map is not in the
  program's key (chip-aligned lanes, no program a layout).
Realistic for a cache the reference stores in 4 (compressed) / 8 (window) bits.

## Consider it instead of
- `ttnn.transformer.sparse_sdpa` when the kv is 4-bit / 8-bit row records, when the window and the top-k part live in
  two tensors, when each device reads its own kv (packed lanes), or when the op must stay inside a core cap.
For a plain bf16 / fp8 / scaled-FP8 kv in one tensor the stock op is the same program.

## Options
Fork additions only; every other argument as `ttnn.transformer.sparse_sdpa` (`sdpa_nanobind.cpp`).
- `kv_format` (`ttnn.bringup.ds41.SparseKVFormat`: BF16, FP8_E4M3, SCALED_FP8, ROW_BFP4, ROW_BFP8).
- `kv_window` (ttnn.Tensor, default None): `[1, 1, Tw, K_DIM]` bf16 DRAM interleaved ROW_MAJOR, or `[1, 1, Tw, 576]`
  uint8 bfloat8_b records, or `[1, 1, Tw / 32, window_block_bytes]` bfloat8_b blocks. ROW_BFP4 needs it; BF16 may take
  a bf16 one. Needs a bf16 q, TOPK > k_chunk_size, no block_cyclic. ROW_BFP4 / ROW_BFP8 need K_DIM 512.
- `max_grid` (ttnn.CoreCoord, default None): main's `sub_core_grids` (or the first sub-device's cores) inside it.
- `kv_staging` (bool, default True: main's plan decides; False: no staging).
- `kv_lanes` (list of up to 8 tensors with kv's shape, dtype and memory config; rows may differ when interleaved),
  `kv_lane_of_chip` (row-major chip index -> lane), `kv_lane_map_runtime` (default False).

## Measured
- SP.2 (8x4, DS41 shapes; tests/perf/test_sp2_model_probe.py / test_sp2_sdpa_probe.py in deepseek_v41_flash_d_p),
  device ms a call, slowest chip: the model's real picks (layer 2, 4x2k lanes, captured in the chunk): in the chunk
  0.5679 -> 0.4414 (-22 %) at 131k, 0.5665 -> 0.5444 (-4 %) at 1M (main's plan stages 1-8 blocks a chip, ~50 % of the
  picks inside). Synthetic random picks on a dense table: +3.1 % / +8.1 % (131k / 1M), lanes +5.1 % / +8.8 %, every
  pick in one block +3.1 %. kv_staging=False = SP.1's committed fork byte for byte and in time (0.4171 / 0.4129,
  lanes 0.4092 / 0.4092, window-only 0.1949). Outputs bit-identical on / off.
- SP.1 (8x4 Galaxy, 64 heads x 256 queries a chip, k_chunk 128, [window 128 | top-k 512], sink, max_grid 11 x 10, the
  model's attention config; tests/perf/test_sp1_sdpa_probe.py in deepseek_v41_flash_d_p, device time a call, slowest
  chip): ROW_BFP4 + bf16 window at 32768 / 261120 history rows 0.4295 / 0.4302 ms (committed fork) -> 0.4147 / 0.4130
  (main's sparse_sdpa), kv_lanes (4 lanes, runtime map) 0.4249 / 0.4259 -> 0.4107 / 0.4114, window-only BF16 (TOPK
  128) 0.1984 -> 0.1956; outputs bit-identical on every case; rel L2 vs float32 on the stored values 0.017 (0.024
  window-only).
- ROW_BFP4 vs BF16 (FIX.8, chunk 5120, 8x4): +2.6 % a call at position 0, +4.2 % at 512k; table DRAM a chip at
  1,044,480 tokens 2570.5 -> 817.4 MiB.
- kv_lanes: bit-identical to per-segment calls on the model's packed oracle (PB.3A).

## Limits
- KV staging (main's #67925 / #68547) runs where main's plan finds it pays for a kv gathered row by row from its pages:
  scaled-FP8 rows and ROW_BFP4 records (interleaved kv). Not staged (as main's BF16 / FP8_E4M3): KV_WINDOW's bf16 rows,
  ROW_BFP8 (kv is the window, read as consecutive rows or 32-row blocks), the window tensor. Main's cost model knows
  no compute bound: on picks spread evenly over a dense table (a per-query bound call) it still stages, and that call
  is 3-9 % slower (DS41-567).
- The fork options keep the whole-token split (no split-K: the window chunk has its own sentinel tail).
- A row-records kv refuses block_cyclic; ROW_BFP8 refuses cache_batch_idx.

## How to call
```python
o = ttnn.bringup.ds41.sparse_sdpa(
    q,  # [1, H, S, 512] bf16 ROW_MAJOR
    records,  # [1, 1, T, 320] uint8: ttnn.bringup.ds41.ckv_bfp4 rows (bfloat4_b)
    index,  # [1, 1, S, 128 + topk] uint32: [window 128 | top-k], each part with its own 0xFFFFFFFF tail
    512,
    kv_format=ttnn.bringup.ds41.SparseKVFormat.ROW_BFP4,
    kv_window=window,  # [1, 1, Tw, 512] bf16 rows (or bfloat8_b records / blocks)
    scale=1.0,
    k_chunk_size=128,
    attention_sink=sink,  # [1, 1, 1, H] bf16
    max_grid=ttnn.CoreCoord(11, 10),
    kv_staging=True,  # main's plan decides (DS41: SDPA_KV_STAGING)
)
```
Packed lanes: add `kv_lanes=[...]`, `kv_lane_of_chip=[...]`, `kv_lane_map_runtime=True` (tt/packed_onecall.sdpa_lanes).
A window-only layer: `kv_format=SparseKVFormat.BF16` on the bf16 region rows, no kv_window (or ROW_BFP8 records).

## Used by
deepseek_v41_flash_d_p: tt/attention.py (TtSparseAttention._sdpa: ROW_BFP4 / ROW_BFP8 / KV_WINDOW / BF16 + max_grid),
tt/packed_onecall.py (sdpa_lanes: ROW_BFP4 + kv_lanes), tt/packed_glued.py (window-only layers, BF16 + max_grid).
