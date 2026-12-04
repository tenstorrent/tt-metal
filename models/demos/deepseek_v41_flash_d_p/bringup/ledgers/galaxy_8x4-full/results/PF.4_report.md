# PF.4: a packed chunk's per-segment served writes and history packs in one call each (PK.1 fix 4)

Switch: `PACKED_SEG_WRITES` (tt/settings.py), `multi` (the change, default) / `per_segment` (the old path), read per
call (hooks.batch_call_settings, refreshed in batch_call_apply's snapshot): both sides share one model load.

## What changed

- **ttnn.bringup.ds41.update_padded_kv_cache_targets** (fork option `targets`, ds41/update_padded_kv_cache): n
  windowed writes of one input into one served-cache tensor in ONE program. Each target's slot, write start, valid
  end and input row offset are common runtime args (the kernels loop the single-target body); distinct slots a call.
- **ttnn.bringup.ds41.ckv_bfp4_rows_targets** (fork option `targets`, ds41/ckv_bfp4_rows): n history packs (each
  its own slab rows -> its own record buffer) in ONE program, the targets' bands split over the grid as one list.
  Addresses, rows and the target count are runtime values: one program for any count (DS41-487: a counted key built
  on fresh chunks, because packs run both inside and outside the gather-hide sub-device grids).
- **tt/compressor.TtServedRows._write_lanes_multi**: a packed chunk's compressed-KV / index-key writes do one row
  gather and one encode a group (as before), then ONE update_padded_kv_cache_targets per (served tensor, layer row,
  input). There is no per-segment slice (ratio 1) and no DeviceScalars pick (ratio > 1).
- **tt/history_gather._pack_targets**: owned_prepare / owned_tails_prepare pack every segment of an owned group in
  ONE ckv_bfp4_rows_targets.
- The same bytes. Fork tests (tests/test_pf4_seg_writes.py, the held mesh): every chip byte-equal to the per-segment
  calls, a second value set and another count with no program built, deterministic. Model: test_packed_fast_tier
  PASS (26 segments vs alone: outputs / served / acks / bystanders 0, max |diff| 0.0), test_packed_deep_sweep PASS
  (484 segments, all 0), test_no_rebuild PASS (0 builds after warm-up in every layout, 8x1k and 8mix included; on vs
  off max |diff| 0.0).
- Rule 20: each segment's slot / start / valid / input row and each pack's source row / count / record row reach the
  device as common runtime args of the two native ops (they were 1-element device-scalar page copies or scalar args
  before). No program key holds a per-chunk value. Rule 18: neither op runs a matmul (dm_grid, 11 x 10).

## Changed ops, device time before / after (one load, op by op)

tests/perf/test_pk1_single_vs_packed.py, `PK1_SIDES=per:PACKED_SEG_WRITES=per_segment` (off = per_segment, on =
multi; one load, alternated per case), the walls' packed switches, real previous chunk first. Each cell is ms on the
run's slowest chip, summed over the chunk (calls), median of 2 profiled runs; the walls are medians of 5 timed runs.
"served writes" = update_padded_kv_cache (+ _targets), "history packs" = ckv_bfp4_rows (+ _targets).

| case | kind | history | wall off -> on (ms) | device off -> on (ms) | ttnn calls off -> on | served writes off -> on (ms, calls) | history packs off -> on (ms, calls) | slices off -> on (ms, calls) |
|---|---|---|---|---|---|---|---|---|
| 4x2k | steady | 51,200 | 95.9 -> 95.8 | 84.13 -> 83.82 | 786 -> 739 | 0.175 (32) -> 0.074 (9) | 0.497 (24) -> 0.156 (6) | 0.078 (11) -> 0.039 (4) |
| 4x2k | resumed | 51,200 | 95.5 -> 95.3 | 84.11 -> 83.45 | 786 -> 738 | 0.182 (32) -> 0.072 (9) | 0.498 (24) -> 0.155 (6) | 0.078 (11) -> 0.039 (4) |
| 4x2k | steady | 262,144 | 99.1 -> 98.7 | 90.15 -> 89.62 | 790 -> 742 | 0.175 (32) -> 0.072 (9) | 0.811 (24) -> 0.520 (6) | 0.077 (11) -> 0.039 (4) |
| 4x2k | resumed | 262,144 | 100.1 -> 99.3 | 89.39 -> 89.51 | 790 -> 742 | 0.184 (32) -> 0.072 (9) | 0.864 (24) -> 0.499 (6) | 0.077 (11) -> 0.039 (4) |
| 4x2k | steady | 1,024,000 | 118.0 -> 117.1 | 106.07 -> 105.27 | 833 -> 784 | 0.176 (32) -> 0.074 (9) | 1.974 (24) -> 1.373 (6) | 0.078 (11) -> 0.040 (4) |
| 4x2k | resumed | 1,024,000 | 118.5 -> 118.0 | 106.27 -> 105.56 | 832 -> 785 | 0.185 (32) -> 0.072 (9) | 1.974 (24) -> 1.332 (6) | 0.076 (11) -> 0.040 (4) |
| 4x1792s | steady | 51,200 | 99.3 -> 97.1 | 85.68 -> 85.09 | 808 -> 744 | 0.208 (40) -> 0.087 (9) | 0.620 (30) -> 0.163 (6) | 0.093 (14) -> 0.041 (4) |
| 4x1792s | resumed | 51,200 | 98.4 -> 98.0 | 85.60 -> 85.03 | 809 -> 744 | 0.208 (40) -> 0.088 (9) | 0.620 (30) -> 0.164 (6) | 0.093 (14) -> 0.041 (4) |
| 4x1792s | steady | 262,144 | 101.5 -> 99.9 | 90.45 -> 89.63 | 812 -> 746 | 0.219 (40) -> 0.085 (9) | 1.022 (30) -> 0.532 (6) | 0.093 (14) -> 0.042 (4) |
| 4x1792s | resumed | 262,144 | 101.6 -> 99.0 | 90.33 -> 90.28 | 812 -> 747 | 0.218 (40) -> 0.087 (9) | 1.059 (30) -> 0.523 (6) | 0.093 (14) -> 0.041 (4) |
| 4x1792s | steady | 1,024,000 | 121.8 -> 118.9 | 109.70 -> 106.98 | 854 -> 789 | 0.221 (40) -> 0.087 (9) | 2.480 (30) -> 1.664 (6) | 0.094 (14) -> 0.042 (4) |
| 4x1792s | resumed | 1,024,000 | 122.2 -> 119.7 | 109.57 -> 108.65 | 854 -> 789 | 0.217 (40) -> 0.090 (9) | 2.480 (30) -> 1.628 (6) | 0.094 (14) -> 0.043 (4) |
| 8x1k | steady | 51,200 | 103.5 -> 101.3 | 88.47 -> 87.42 | 895 -> 786 | 0.333 (64) -> 0.134 (13) | 0.992 (48) -> 0.242 (6) | 0.170 (27) -> 0.088 (11) |
| 8x1k | resumed | 51,200 | 101.8 -> 101.1 | 88.11 -> 87.44 | 895 -> 786 | 0.350 (64) -> 0.140 (13) | 0.994 (48) -> 0.243 (6) | 0.170 (27) -> 0.087 (11) |
| 8x1k | steady | 262,144 | 105.4 -> 102.4 | 92.49 -> 92.56 | 897 -> 788 | 0.334 (64) -> 0.135 (13) | 1.634 (48) -> 0.769 (6) | 0.170 (27) -> 0.088 (11) |
| 8x1k | resumed | 262,144 | 103.3 -> 102.1 | 92.40 -> 92.09 | 898 -> 788 | 0.334 (64) -> 0.135 (13) | 1.673 (48) -> 0.760 (6) | 0.170 (27) -> 0.087 (11) |
| 8x1k | steady | 1,024,000 | 126.7 -> 125.8 | 115.20 -> 115.61 | 934 -> 826 | 0.335 (64) -> 0.135 (13) | 3.953 (48) -> 2.513 (6) | 0.169 (27) -> 0.087 (11) |
| 8x1k | resumed | 1,024,000 | 126.7 -> 125.1 | 114.12 -> 115.87 | 935 -> 826 | 0.354 (64) -> 0.141 (13) | 3.940 (48) -> 2.531 (6) | 0.171 (27) -> 0.087 (11) |

- Launches: -47 to -49 a chunk (4 x 2k), -64 to -66 (4 x 1792s), -108 to -110 (8 x 1k). update_padded_kv_cache 32 /
  40 / 64 -> 9 / 9 / 13 (8 x 1k: the index keys' fp8 encode runs in 2 groups, so 2 inputs a key role), ckv_bfp4_rows
  24 / 30 / 48 -> 6, slices 11 / 14 / 27 -> 4 / 4 / 11, plus the DeviceScalars page copies the metadata writes no
  longer pick.
- Device: the three changed op kinds sum -0.5..-0.7 ms (4 x 2k), -0.6..-1.0 (4 x 1792s), -1.0..-1.7 ms (8 x 1k).
  Most of it is the packs: one program spreads every segment's bands over the whole grid, where the per-segment
  programs left cores idle at short histories.
- Host (cProfile, one run a side; 4 x 2k and 8 x 1k): write_lanes 4.7-4.9 -> 3.3-3.7 ms a chunk (4 x 2k), 8.0-8.2 ->
  4.9-5.0 ms (8 x 1k). The group packs (_pack_targets) 1.0-1.2 -> 0.8 ms (4 x 2k at 51,200 / 262,144), 1.9-4.7 ->
  1.0-1.1 ms (8 x 1k). At 1M on 4 x 2k the on side's pack call read 1.7-1.8 ms: a call that blocks on queue
  back-pressure is timed with its wait (DS41-388).
- Wall in that load: 4 x 2k -0.1..-0.9 ms, 4 x 1792s -0.4..-2.9 ms, 8 x 1k -0.7..-3.0 ms; every one of the 18 cells
  is lower on.

## A/B table: change-on ladder (measure --task PF.4) against the latest recorded packed ladder (PF.2)

The orchestrator's own on / off A/B is the verdict. This compares the change-on run of this step's code (`measure
--task PF.4`: test_packed_walls rungs, LADDER_POS=51200,262144,1024000) with PF.2's recorded ladder, the latest one
taken before this change (PF.3 touched only the single path). These are different runs, so ±1-3 ms is noise
(device from one profiled run a cell).

| case | history | steady wall PF.2 -> PF.4 on | resumed wall PF.2 -> PF.4 on | steady device PF.2 -> on | resumed device PF.2 -> on |
|---|---|---|---|---|---|
| 4x2k | 51,200 | 98.5 -> 95.3 | 99.0 -> 97.3 | 82.41 -> 81.79 | 83.83 -> 81.96 |
| 4x2k | 262,144 | 104.5 -> 99.0 | 101.4 -> 99.5 | 88.97 -> 89.33 | 88.99 -> 88.15 |
| 4x2k | 1,024,000 | 117.6 -> 116.5 | 117.2 -> 116.7 | 106.54 -> 110.07 | 107.88 -> 106.58 |
| 4x1792s | 51,200 | 100.1 -> 99.5 | 99.6 -> 99.4 | 84.2 -> 83.3 | 83.44 -> 82.67 |
| 4x1792s | 262,144 | 103.3 -> 100.6 | 103.8 -> 99.3 | 90.8 -> 88.99 | 90.24 -> 88.99 |
| 4x1792s | 1,024,000 | 120.5 -> 119.1 | 120.8 -> 120.5 | 108.14 -> 107.9 | 108.54 -> 107.61 |
| 8x1k | 51,200 | 101.8 -> 101.7 | 101.8 -> 101.3 | 87.39 -> 86.12 | 86.73 -> 86.62 |
| 8x1k | 262,144 | 107.0 -> 103.4 | 106.9 -> 102.5 | 92.54 -> 92.82 | 92.26 -> 91.32 |
| 8x1k | 1,024,000 | 128.2 -> 125.7 | 127.7 -> 126.7 | 115.08 -> 113.76 | 114.46 -> 113.31 |

## Notes

- 1 x 8k and the single path: unchanged (one segment never takes write_lanes or a group pack).
- test_packed_fast_tier's 330 s budget includes the model load and cold kernel JIT when it is a process's first test
  (DS41-488). After the C++ build it read 376 s (load 138.6 s + compile 108.9 s, every check 0), and 134 / 139.5 s
  on the held model.
