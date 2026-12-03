# PK.1: why one 8192-token segment on the packed path (1x8k) is slower than one 8192 request on the single path

OWNER 2026-12-03 (investigation, no model change). galaxy_8x4, chunk 8192, layers 0-20 (DECODER_SKIP=decode), PL.3's
packed switches, ONE model load on the resident runner (three probe passes in it). Probe:
`tests/perf/test_pk1_single_vs_packed.py`. Raw data: `/scratch/dnijemcevic/pk1/profile.json` (PL.3's conditions),
`profile_fill.json` (real history + the A/B sides), `profile_fill_cprof.json` (host profile, real 1M history).

## Answer

1. **Most of the gap PL.3 shows comes from its single ladder's private state, not from the packed path.**
   PL.3's single number (tests/test_skip_positions._point) runs one request over a private `model.new_state(h + 8192)`.
   The server never runs that. The serving single path (`runtime._run` over a slot's served state, `single_slot`
   here) is itself slower:
   - unwritten history: device +1.9 / +1.7 ms at 51,200 and +3.5 / +3.1 ms at 1,024,000 (steady / resumed); host
     +3.2..6.5 ms.
   - real history: +2.8 / +2.5 ms and +1.5 / +0.0 ms.
   It is the same 8192 tokens on the same steps. The difference is the history buffer that sparse_sdpa reads and the
   serving entry's host work (section 3a).
2. **Against the serving single path, the packed 1x8k is +0.7..0.9 ms device at 51,200 and +1.7..2.5 ms at
   1,024,000, and FASTER in wall.** Walls: -1.8 / -0.1 ms at 51,200 and -2.6 / -4.1 ms at 1,024,000 (unwritten
   history); -6.4 / +5.0 and -2.4 / -4.3 ms (real history; the +5.0 is one noisy rung, spread 47 ms).
   With one segment the packed path runs the single path's own attention steps (`packed_device._seg_steps` ->
   `model.attention` / `sparse_attention` / `single_gather`). Only two things differ, each measured:
   - **(a) MOE_HEAD_ORDER=free on every packed chunk**: one more TP all_to_all_async_generic a layer, the shared
     expert's columns to the owner rows (`moe_block_v2_adapter._own_rows` `se_cols`). 20 calls, 0.9-1.4 ms rt-summed.
     A/B with MOE_HEAD_ORDER=source: device -0.6..-1.2 ms at every packing.
   - **(b) At histories of 393,216 and up, the 1x8k history gathers run serially at the first engram wait.** They are
     3 x high_bw_all_gather of ~1.05 ms each, 3.0-3.9 ms rt-summed in "engram_rows", in place of GS.1's single gather
     engine (0.7-1.1 ms). GE.1's packed engine takes only owned items (`gather_hide.Hide`: `all(OwnedGroup)`), and a
     one-segment chunk's history is a whole-mesh item. It is exactly the single path with SINGLE_GATHER_ENGINE=off:
     the same 3 x 1.05 ms calls, high_bw_all_gather 4.75 / 4.97 vs 5.06 / 5.01 ms.
   - The rest nets to -1.3..+0.6 ms: ops that on the single path run beside the gather engine, and noise.
3. **The per-segment overheads (2x4k / 4x2k / 4x1792s / 8x1k over 1x8k) are a different matter:** +3.4 (2x4k,
   unwritten history) / +5.1 / +6.5 / +8.5 ms device at 51,200 with real history. They are listed in section 4, split into per-history work (inherent:
   more context) and per-segment launches (fixable).
4. **The section labels in PL.3 do not compare.** On the one-segment path the attention steps run inside q_a's
   override, and no attention / indexer / kv signpost fires (q_a 47.7 ms = ring_indexer_score 21.6 + sparse_sdpa 9.9 +
   ...). The indexer's last "indexer_topk" signpost stays open over the next attention ops (indexer_topk 5.7 ms =
   sparse_sdpa 1.9 + grouped_matmul 1.0 + top-k 0.64 + ...). "engram_rows" holds the serial history gathers of (b)
   (4.55 vs 1.52 ms). The same ops by name and layer tell the story (tables below).

## 1. Walls, device and host per case

Wall: median of 10 timed chunks after warm-up, program-cache misses refused, the real previous chunk run untimed
before each (the ladder's method). Device: median of 3 real-time-profiled runs, the slowest chip's summed program
times (PL.3's metric). "Unwritten" is PL.3's ladder history: only the previous chunk was ever written into the
history rows. "Real" means every state and slot was first filled with the real chunks [0, h) (PK1_FILL).

| case | kind | history | wall (unwritten) | device | wall - device | wall (real history) | device | wall - device |
|---|---|---|---|---|---|---|---|---|
| single_priv | steady | 51200 | 88.2 | 78.34 | 9.9 | 89.7 | 79.10 | 10.6 |
| single_slot | steady | 51200 | 93.3 | 80.21 | 13.1 | 99.9 | 81.86 | 18.0 |
| 1x8k | steady | 51200 | 91.5 | 80.89 | 10.6 | 93.5 | 82.79 | 10.7 |
| 2x4k | steady | 51200 | 96.4 | 84.33 | 12.1 | - | - | - |
| 4x2k | steady | 51200 | 97.5 | 85.54 | 12.0 | 100.2 | 87.91 | 12.3 |
| 4x1792s | steady | 51200 | 100.0 | 87.58 | 12.4 | 110.4 | 89.28 | 21.1 |
| 8x1k | steady | 51200 | 104.6 | 90.05 | 14.6 | 105.7 | 91.30 | 14.4 |
| single_priv | resumed | 51200 | 90.9 | 79.71 | 11.2 | 92.0 | 80.52 | 11.5 |
| single_slot | resumed | 51200 | 95.9 | 81.44 | 14.5 | 97.6 | 83.01 | 14.6 |
| 1x8k | resumed | 51200 | 95.8 | 82.34 | 13.5 | 102.6 | 83.90 | 18.7 |
| 2x4k | resumed | 51200 | 95.9 | 84.25 | 11.6 | - | - | - |
| 4x2k | resumed | 51200 | 97.4 | 85.99 | 11.4 | 100.1 | 88.18 | 11.9 |
| 4x1792s | resumed | 51200 | 100.2 | 87.60 | 12.6 | 100.6 | 89.18 | 11.4 |
| 8x1k | resumed | 51200 | 103.5 | 89.41 | 14.1 | 105.5 | 90.84 | 14.7 |
| single_priv | steady | 1024000 | 111.2 | 99.81 | 11.4 | 121.6 | 102.22 | 19.4 |
| single_slot | steady | 1024000 | 118.0 | 103.31 | 14.7 | 125.2 | 103.77 | 21.4 |
| 1x8k | steady | 1024000 | 115.4 | 105.06 | 10.3 | 122.8 | 106.12 | 16.7 |
| 2x4k | steady | 1024000 | 118.1 | 105.86 | 12.2 | - | - | - |
| 4x2k | steady | 1024000 | 120.3 | 109.35 | 11.0 | 127.3 | 107.66 | 19.6 |
| 4x1792s | steady | 1024000 | 123.2 | 111.15 | 12.1 | 130.9 | 111.88 | 19.0 |
| 8x1k | steady | 1024000 | 130.0 | 117.39 | 12.6 | 135.8 | 116.55 | 19.2 |
| single_priv | resumed | 1024000 | 111.5 | 101.45 | 10.0 | 123.0 | 103.82 | 19.2 |
| single_slot | resumed | 1024000 | 121.1 | 104.52 | 16.6 | 127.2 | 103.86 | 23.3 |
| 1x8k | resumed | 1024000 | 117.0 | 106.42 | 10.6 | 122.9 | 106.33 | 16.6 |
| 2x4k | resumed | 1024000 | 118.1 | 106.25 | 11.8 | - | - | - |
| 4x2k | resumed | 1024000 | 120.9 | 110.24 | 10.7 | 126.0 | 108.62 | 17.4 |
| 4x1792s | resumed | 1024000 | 122.7 | 112.81 | 9.9 | 129.7 | 114.95 | 14.7 |
| 8x1k | resumed | 1024000 | 128.5 | 117.77 | 10.7 | 135.8 | 116.46 | 19.3 |

The PL.3 reproduction holds: single_priv vs 1x8k is +2.6 / +2.6 ms device and +3.3 / +4.9 ms wall at 51,200, and
+5.3 / +5.0 ms device and +4.2 / +5.5 ms wall at 1,024,000 (PL.3: +2.2 / +4.4 device). The real-history pass shows
every path's wall rising at 1M (single_priv 111.2 -> 121.6 ms) with the device sums nearly flat. That is not packed
specific (section 5).

## 2. Op by op (unwritten history, PL.3's conditions)

ms on the run's slowest chip, summed over the chunk (calls); the median of 3 profiled runs per op. Rows are ops whose
time differs by >= 0.1 ms across the columns.

### steady, 51200

| op | single_priv | single_slot | 1x8k | 2x4k | 4x2k | 4x1792s | 8x1k |
|---|---|---|---|---|---|---|---|
| routed_experts_combine | 21.10 (20) | 21.26 (20) | 21.23 (20) | 21.28 (20) | 21.10 (20) | 21.41 (20) | 21.79 (20) |
| sparse_sdpa | 9.76 (20) | 11.42 (20) | 11.47 (20) | 11.09 (20) | 11.21 (20) | 11.38 (20) | 11.43 (20) |
| sparse_dispatch_2d | 7.82 (20) | 7.59 (20) | 7.61 (20) | 7.62 (20) | 7.97 (20) | 8.27 (20) | 8.20 (20) |
| mhc_post | 7.18 (42) | 7.41 (42) | 7.09 (42) | 7.33 (42) | 7.43 (42) | 7.34 (42) | 7.65 (42) |
| grouped_matmul | 6.54 (40) | 6.64 (40) | 6.54 (40) | 6.74 (40) | 6.78 (40) | 6.73 (40) | 6.66 (40) |
| moe_head | 5.91 (20) | 5.76 (20) | 5.72 (20) | 6.40 (20) | 6.08 (20) | 6.06 (20) | 5.82 (20) |
| layer_send | 2.13 (40) | 2.11 (40) | 1.99 (40) | 2.00 (40) | 2.81 (40) | 3.98 (40) | 4.51 (40) |
| chunk_program | 0.10 (7) | 0.10 (7) | 0.13 (8) | 2.32 (20) | 2.06 (20) | 2.28 (20) | 2.58 (20) |
| ring_indexer_score | 1.35 (3) | 1.45 (3) | 1.47 (3) | 1.68 (3) | 1.67 (3) | 1.66 (3) | 1.65 (3) |
| all_to_all_async_generic | 0.38 (3) | 0.36 (3) | 1.41 (23) | 1.39 (23) | 1.33 (23) | 1.33 (23) | 1.40 (23) |
| high_bw_all_gather | 1.15 (20) | 1.24 (21) | 1.18 (20) | 0.67 (14) | 0.70 (14) | 0.69 (14) | 0.70 (14) |
| unpack_fp8_rows | 0.14 (6) | 0.14 (6) | 0.14 (6) | 0.29 (12) | 0.57 (24) | 0.72 (30) | 1.14 (48) |
| ckv_bfp4_rows | 0.12 (6) | 0.12 (6) | 0.12 (6) | 0.25 (12) | 0.50 (24) | 0.62 (30) | 0.99 (48) |
| copy_host_to_device_tensor | 0.68 (2) | 0.29 (2) | 0.33 (2) | 0.12 (1) | 0.08 (1) | 0.02 (1) | 0.02 (1) |
| update_padded_kv_cache | 0.05 (8) | 0.05 (8) | 0.05 (8) | 0.09 (16) | 0.19 (32) | 0.23 (40) | 0.37 (64) |
| multiply | 0.11 (21) | 0.11 (21) | 0.11 (21) | 0.34 (49) | 0.34 (49) | 0.34 (49) | 0.34 (49) |
| embedding | 0.08 (9) | 0.08 (9) | 0.08 (9) | 0.11 (9) | 0.17 (9) | 0.20 (9) | 0.31 (9) |
| slice | 0.11 (22) | 0.03 (2) | 0.03 (2) | 0.05 (6) | 0.08 (11) | 0.09 (14) | 0.17 (27) |
| pack_fp8_rows | 0.04 (4) | 0.04 (4) | 0.04 (4) | 0.05 (4) | 0.07 (5) | 0.08 (5) | 0.15 (9) |
| slice_write | 0.10 (23) | 0.14 (3) | 0.14 (3) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.00 (0) |
| every other op | 14.11 | 14.22 | 14.13 | 14.31 | 14.38 | 14.36 | 14.38 |
| **sum, slowest chip** | 78.95 | 80.56 | 81.00 | 84.13 | 85.52 | 87.81 | 90.25 |
| device ms (PL.3's metric) | 78.34 | 80.21 | 80.89 | 84.33 | 85.54 | 87.58 | 90.05 |
| wall ms | 88.2 | 93.3 | 91.5 | 96.4 | 97.5 | 100.0 | 104.6 |
| ttnn calls a chunk | 703 | 664 | 684 | 738 | 786 | 809 | 894 |

### resumed, 51200

| op | single_priv | single_slot | 1x8k | 2x4k | 4x2k | 4x1792s | 8x1k |
|---|---|---|---|---|---|---|---|
| routed_experts_combine | 21.13 (20) | 20.91 (20) | 21.41 (20) | 21.12 (20) | 21.30 (20) | 21.73 (20) | 21.71 (20) |
| sparse_sdpa | 9.91 (20) | 11.16 (20) | 11.47 (20) | 11.28 (20) | 11.01 (20) | 10.94 (20) | 11.47 (20) |
| sparse_dispatch_2d | 7.40 (20) | 7.56 (20) | 7.66 (20) | 7.66 (20) | 8.08 (20) | 7.96 (20) | 8.10 (20) |
| mhc_post | 7.09 (42) | 7.07 (42) | 7.03 (42) | 7.17 (42) | 7.30 (42) | 7.92 (42) | 7.29 (42) |
| grouped_matmul | 6.65 (40) | 6.68 (40) | 6.65 (40) | 6.78 (40) | 6.96 (40) | 6.74 (40) | 6.65 (40) |
| moe_head | 5.72 (20) | 5.79 (20) | 5.86 (20) | 6.30 (20) | 6.23 (20) | 5.79 (20) | 5.76 (20) |
| layer_send | 2.24 (40) | 2.28 (40) | 1.68 (40) | 1.94 (40) | 2.89 (40) | 3.86 (40) | 4.70 (40) |
| chunk_program | 0.93 (16) | 0.92 (16) | 0.96 (17) | 2.15 (20) | 2.09 (20) | 2.24 (20) | 2.22 (20) |
| all_to_all_async_generic | 0.38 (3) | 0.34 (3) | 1.26 (23) | 1.93 (23) | 1.37 (23) | 1.35 (23) | 1.42 (23) |
| ring_indexer_score | 1.35 (3) | 1.47 (3) | 1.45 (3) | 1.67 (3) | 1.68 (3) | 1.66 (3) | 1.66 (3) |
| to_layout | 1.23 (39) | 1.23 (39) | 1.23 (39) | 1.07 (31) | 1.09 (32) | 1.09 (32) | 1.12 (36) |
| high_bw_all_gather | 1.14 (20) | 1.12 (21) | 1.23 (20) | 0.72 (14) | 0.69 (14) | 0.69 (14) | 0.71 (14) |
| unpack_fp8_rows | 0.14 (6) | 0.14 (6) | 0.14 (6) | 0.29 (12) | 0.57 (24) | 0.72 (30) | 1.14 (48) |
| ckv_bfp4_rows | 0.12 (6) | 0.12 (6) | 0.12 (6) | 0.25 (12) | 0.50 (24) | 0.62 (30) | 0.99 (48) |
| untilize_with_unpadding | 0.88 (39) | 0.88 (39) | 0.88 (39) | 0.63 (31) | 0.63 (31) | 0.63 (31) | 0.63 (31) |
| copy_host_to_device_tensor | 0.61 (2) | 0.71 (2) | 0.23 (2) | 0.14 (2) | 0.28 (2) | 0.06 (2) | 0.17 (2) |
| update_padded_kv_cache | 0.05 (8) | 0.05 (8) | 0.05 (8) | 0.09 (16) | 0.19 (32) | 0.22 (40) | 0.37 (64) |
| embedding | 0.08 (9) | 0.08 (9) | 0.08 (9) | 0.11 (9) | 0.17 (9) | 0.20 (9) | 0.31 (9) |
| slice | 0.13 (28) | 0.05 (8) | 0.05 (8) | 0.05 (6) | 0.08 (11) | 0.09 (14) | 0.17 (27) |
| pack_fp8_rows | 0.04 (4) | 0.04 (4) | 0.04 (4) | 0.05 (4) | 0.07 (5) | 0.08 (5) | 0.15 (9) |
| slice_write | 0.10 (23) | 0.14 (3) | 0.14 (3) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.00 (0) |
| every other op | 12.83 | 12.88 | 12.84 | 12.92 | 12.98 | 12.96 | 12.94 |
| **sum, slowest chip** | 80.16 | 81.63 | 82.45 | 84.32 | 86.16 | 87.58 | 89.68 |
| device ms (PL.3's metric) | 79.71 | 81.44 | 82.34 | 84.25 | 85.99 | 87.60 | 89.41 |
| wall ms | 90.9 | 95.9 | 95.8 | 95.9 | 97.4 | 100.2 | 103.5 |
| ttnn calls a chunk | 750 | 711 | 731 | 739 | 787 | 810 | 895 |

### steady, 1024000

| op | single_priv | single_slot | 1x8k | 2x4k | 4x2k | 4x1792s | 8x1k |
|---|---|---|---|---|---|---|---|
| ring_indexer_score | 21.46 (3) | 21.48 (3) | 21.49 (3) | 22.20 (3) | 22.20 (3) | 22.21 (3) | 22.22 (3) |
| routed_experts_combine | 19.11 (20) | 19.45 (20) | 19.34 (20) | 19.08 (20) | 18.56 (20) | 18.44 (20) | 19.32 (20) |
| sparse_sdpa | 9.40 (20) | 12.20 (20) | 11.81 (20) | 11.79 (20) | 12.02 (20) | 11.87 (20) | 12.05 (20) |
| unpack_fp8_rows | 0.92 (6) | 0.92 (6) | 0.91 (6) | 2.02 (12) | 3.99 (24) | 4.99 (30) | 7.97 (48) |
| mhc_post | 7.32 (42) | 7.54 (42) | 7.32 (42) | 7.68 (42) | 7.53 (42) | 7.55 (42) | 7.66 (42) |
| sparse_dispatch_2d | 7.15 (20) | 7.38 (20) | 7.37 (20) | 7.32 (20) | 6.58 (20) | 6.66 (20) | 6.80 (20) |
| grouped_matmul | 6.97 (40) | 6.89 (40) | 6.54 (40) | 6.78 (40) | 6.77 (40) | 6.79 (40) | 6.65 (40) |
| moe_head | 5.89 (20) | 5.93 (20) | 5.92 (20) | 6.03 (20) | 5.72 (20) | 5.66 (20) | 5.98 (20) |
| layer_send | 2.21 (40) | 2.14 (40) | 1.86 (40) | 2.17 (40) | 3.11 (40) | 3.93 (40) | 4.56 (40) |
| linear | 4.51 (54) | 4.42 (54) | 4.38 (54) | 4.49 (54) | 4.50 (54) | 4.49 (54) | 4.41 (54) |
| high_bw_all_gather | 1.13 (17) | 1.19 (18) | 4.14 (20) | 0.70 (14) | 0.71 (14) | 0.73 (14) | 0.73 (14) |
| ckv_bfp4_rows | 0.51 (6) | 0.51 (6) | 0.48 (6) | 0.98 (12) | 1.97 (24) | 2.46 (30) | 3.96 (48) |
| rotary_embedding_indexed | 3.91 (71) | 3.90 (71) | 3.66 (71) | 3.73 (71) | 3.76 (71) | 3.75 (71) | 3.73 (71) |
| all_to_all_async_generic | 0.34 (3) | 0.36 (3) | 1.27 (23) | 1.35 (23) | 1.40 (23) | 1.63 (23) | 1.41 (23) |
| gather_engine | 0.96 (17) | 1.10 (17) | 0.00 (0) | 0.88 (45) | 0.37 (43) | 0.67 (41) | 0.35 (37) |
| block_gather | 0.79 (3) | 0.95 (3) | 0.95 (3) | 0.83 (3) | 0.85 (3) | 0.87 (3) | 0.86 (3) |
| chunk_program | 0.10 (7) | 0.10 (7) | 0.13 (8) | 0.52 (11) | 0.67 (11) | 0.67 (11) | 0.60 (11) |
| copy_host_to_device_tensor | 0.31 (2) | 0.43 (2) | 0.39 (2) | 0.33 (2) | 0.16 (2) | 0.14 (2) | 0.32 (1) |
| update_padded_kv_cache | 0.05 (8) | 0.05 (8) | 0.05 (8) | 0.10 (16) | 0.17 (32) | 0.22 (40) | 0.34 (64) |
| multiply | 0.11 (21) | 0.11 (21) | 0.11 (21) | 0.34 (49) | 0.34 (49) | 0.34 (49) | 0.34 (49) |
| embedding | 0.08 (9) | 0.08 (9) | 0.08 (9) | 0.11 (9) | 0.17 (9) | 0.20 (9) | 0.31 (9) |
| slice | 0.03 (2) | 0.03 (2) | 0.03 (2) | 0.05 (6) | 0.08 (11) | 0.09 (14) | 0.17 (27) |
| pack_fp8_rows | 0.04 (4) | 0.04 (4) | 0.04 (4) | 0.05 (4) | 0.07 (5) | 0.09 (5) | 0.15 (9) |
| slice_write | 0.07 (3) | 0.13 (3) | 0.13 (3) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.00 (0) |
| every other op | 6.59 | 6.57 | 6.57 | 6.60 | 6.71 | 6.68 | 6.80 |
| **sum, slowest chip** | 99.94 | 103.89 | 104.96 | 106.14 | 108.41 | 111.14 | 117.69 |
| device ms (PL.3's metric) | 99.81 | 103.31 | 105.06 | 105.86 | 109.35 | 111.15 | 117.39 |
| wall ms | 111.2 | 118.0 | 115.4 | 118.1 | 120.3 | 123.2 | 130.0 |
| ttnn calls a chunk | 689 | 690 | 696 | 787 | 833 | 854 | 934 |

### resumed, 1024000

| op | single_priv | single_slot | 1x8k | 2x4k | 4x2k | 4x1792s | 8x1k |
|---|---|---|---|---|---|---|---|
| ring_indexer_score | 21.46 (3) | 21.46 (3) | 21.46 (3) | 22.21 (3) | 22.23 (3) | 22.22 (3) | 22.19 (3) |
| routed_experts_combine | 19.07 (20) | 19.26 (20) | 19.55 (20) | 19.16 (20) | 18.60 (20) | 18.75 (20) | 19.51 (20) |
| sparse_sdpa | 9.52 (20) | 11.86 (20) | 11.77 (20) | 11.49 (20) | 11.98 (20) | 11.89 (20) | 11.74 (20) |
| unpack_fp8_rows | 0.92 (6) | 0.91 (6) | 0.91 (6) | 2.03 (12) | 3.99 (24) | 4.98 (30) | 7.97 (48) |
| mhc_post | 7.16 (42) | 7.42 (42) | 7.26 (42) | 7.56 (42) | 7.27 (42) | 7.54 (42) | 7.29 (42) |
| sparse_dispatch_2d | 7.20 (20) | 7.22 (20) | 7.42 (20) | 7.28 (20) | 6.60 (20) | 6.55 (20) | 6.85 (20) |
| grouped_matmul | 7.04 (40) | 7.05 (40) | 6.52 (40) | 6.85 (40) | 6.78 (40) | 6.78 (40) | 6.79 (40) |
| moe_head | 5.71 (20) | 6.28 (20) | 6.07 (20) | 6.07 (20) | 5.99 (20) | 6.00 (20) | 5.73 (20) |
| linear | 4.50 (54) | 4.49 (54) | 4.38 (54) | 4.49 (54) | 5.30 (54) | 5.07 (54) | 4.49 (54) |
| layer_send | 2.05 (40) | 2.09 (40) | 1.94 (40) | 2.06 (40) | 2.80 (40) | 3.73 (40) | 4.65 (40) |
| high_bw_all_gather | 1.05 (17) | 1.29 (18) | 4.28 (20) | 0.73 (14) | 0.75 (14) | 0.74 (14) | 0.73 (14) |
| rotary_embedding_indexed | 3.99 (71) | 3.99 (71) | 3.66 (71) | 4.04 (71) | 3.72 (71) | 4.18 (71) | 3.76 (71) |
| ckv_bfp4_rows | 0.52 (6) | 0.52 (6) | 0.49 (6) | 0.99 (12) | 1.97 (24) | 2.46 (30) | 3.96 (48) |
| all_to_all_async_generic | 0.35 (3) | 0.35 (3) | 1.35 (23) | 1.37 (23) | 1.40 (23) | 1.31 (23) | 1.43 (23) |
| to_layout | 1.23 (39) | 1.23 (39) | 1.24 (39) | 1.08 (31) | 1.09 (32) | 1.10 (32) | 1.12 (36) |
| gather_engine | 0.91 (17) | 0.67 (17) | 0.00 (0) | 1.16 (45) | 0.68 (43) | 0.35 (41) | 0.35 (37) |
| block_gather | 0.78 (3) | 0.95 (3) | 0.96 (3) | 0.86 (3) | 0.85 (3) | 0.85 (3) | 0.85 (3) |
| chunk_program | 0.93 (16) | 0.92 (16) | 0.95 (17) | 0.47 (11) | 0.64 (11) | 0.52 (11) | 0.64 (11) |
| untilize_with_unpadding | 0.88 (39) | 0.88 (39) | 0.88 (39) | 0.63 (31) | 0.64 (31) | 0.63 (31) | 0.64 (31) |
| update_padded_kv_cache | 0.05 (8) | 0.05 (8) | 0.05 (8) | 0.10 (16) | 0.17 (32) | 0.22 (40) | 0.35 (64) |
| embedding | 0.08 (9) | 0.08 (9) | 0.08 (9) | 0.11 (9) | 0.17 (9) | 0.20 (9) | 0.31 (9) |
| copy_host_to_device_tensor | 0.14 (1) | 0.22 (2) | 0.07 (2) | 0.15 (2) | 0.15 (2) | 0.11 (2) | 0.12 (2) |
| slice | 0.05 (8) | 0.05 (8) | 0.05 (8) | 0.05 (6) | 0.08 (11) | 0.09 (14) | 0.17 (27) |
| pack_fp8_rows | 0.04 (4) | 0.04 (4) | 0.04 (4) | 0.05 (4) | 0.07 (5) | 0.09 (5) | 0.15 (9) |
| slice_write | 0.07 (3) | 0.12 (3) | 0.13 (3) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.00 (0) |
| every other op | 5.20 | 5.20 | 5.16 | 5.24 | 5.29 | 5.30 | 5.40 |
| **sum, slowest chip** | 100.88 | 104.61 | 106.65 | 106.22 | 109.22 | 111.66 | 117.17 |
| device ms (PL.3's metric) | 101.45 | 104.52 | 106.42 | 106.25 | 110.24 | 112.81 | 117.77 |
| wall ms | 111.5 | 121.1 | 117.0 | 118.1 | 120.9 | 122.7 | 128.5 |
| ttnn calls a chunk | 735 | 737 | 743 | 787 | 833 | 854 | 935 |

## 3. Attribution of single -> 1x8k

Device (rt sums on the slowest chip, per op, the median of 3 runs); then walls.

| step | kind, history | device | sparse_sdpa | all_to_all | high_bw_all_gather | gather_engine | rest | host (wall - device) | wall |
|---|---|---|---|---|---|---|---|---|---|
| (a) private -> served slot | steady 51200 | +1.86 | +1.66 | -0.02 | +0.09 | 0 | -0.13 | +3.2 | +5.1 |
| | resumed 51200 | +1.73 | +1.26 | -0.03 | -0.03 | 0 | +0.28 | +3.3 | +5.0 |
| | steady 1024000 | +3.50 | +2.81 | +0.02 | +0.07 | +0.13 | +0.92 | +3.3 | +6.8 |
| | resumed 1024000 | +3.07 | +2.34 | 0.00 | +0.24 | -0.24 | +1.39 | +6.5 | +9.6 |
| (b) served slot -> 1x8k | steady 51200 | +0.68 | +0.05 | +1.05 | -0.07 | 0 | -0.59 | -2.5 | -1.8 |
| | resumed 51200 | +0.90 | +0.31 | +0.91 | +0.11 | 0 | -0.51 | -1.0 | -0.1 |
| | steady 1024000 | +1.74 | -0.39 | +0.91 | +2.95 | -1.10 | -1.30 | -4.3 | -2.6 |
| | resumed 1024000 | +1.90 | -0.09 | +1.00 | +2.99 | -0.67 | -1.19 | -6.0 | -4.1 |
| (a), real history | steady / resumed 51200 | +2.76 / +2.49 | +2.32 / +1.41 | | | | | +7.4 / +3.1 | +10.2 / +5.6 |
| | steady / resumed 1M | +1.54 / +0.03 | +0.71 / +0.99 | | | | | +2.1 / +4.2 | +3.6 / +4.2 |
| (b), real history | steady / resumed 51200 | +0.94 / +0.89 | -0.83 / -0.07 | +1.22 / +1.39 | +0.03 / -0.11 | 0 | | -7.3 / +4.1 | -6.4 / +5.0 |
| | steady / resumed 1M | +2.36 / +2.48 | -0.12 / -0.37 | +1.05 / +1.15 | +3.43 / +3.85 | -0.83 / -0.74 | | -4.8 / -6.8 | -2.4 / -4.3 |

### (a) private state -> served slot: not the packed path, but in PL.3's comparison

- **sparse_sdpa, layers 2-19, 1.3-2.8 ms.** It is the same call with the same queries and top-k sizes. The second
  input is the source's gathered history records buffer, sized by the state's capacity: `32768x320 u8` for the
  private state at 51,200 (h + 8192), `524288x320 u8` for a slot (the 1M capacity). At 51,200 every compressed
  layer's call takes +100-230 us with the capacity-sized buffer: 430-455 vs 540-680 us per layer with real history,
  548 vs 680 unwritten. The buffers hold the same valid rows. At 1M (516096 vs 524288 rows) the gap is +2.8 ms
  unwritten and +0.7 ms with real history, so the unwritten history's data moves the call there too (top-k over
  never-written keys).
  - Cause not isolated. The buffer's capacity is the only input difference at 51,200.
  - Next step: an op-level probe (`tests/perf`, mesh only): one sparse_sdpa, the same records and indices, the buffer
    at 32768 vs 524288 rows.
  - It hits every serving chunk of BOTH paths at short context.
- **Host +3.2..6.5 ms.** The serving entry reads the engine input back first (`adapter._host_ids`: one `to_torch` per
  SP row, 2.0-3.7 ms, before `begin_chunk` starts the engram job). The engram wait at the first engram layer then
  grows (`_wait_job` 4.0-5.9 ms vs < 0.7). The packed entry reads back once (`packed_device.ids_from_input`,
  0.7-1.2 ms; 6.6 ms in one real-history run).
- copy_host_to_device_tensor -0.4 ms: the private path uploads the ids for the embedding; the slot path makes them on
  the device (POS_DYNAMIC).

### (b) served slot -> 1x8k: what the packed path adds with one segment

| item | ms a chunk | inherent? | evidence |
|---|---|---|---|
| MOE_HEAD_ORDER=free: one TP all_to_all a layer (the shared expert's columns to the owner rows) | device +0.9..1.4 rt-summed; A/B source: -0.6..-1.2 device, walls -0.4..-8.2 (noisy) | **missed optimisation**: with one segment the order buys nothing (the segment always starts at chip 0). With several it buys placement-independent bits (DS41-339 / OV-65) at a cost that a fused move could avoid | 20 extra calls `1024x1280 bf16, in_dim 3 -> out_dim 2, cluster_axis 1` in "experts", 35-100 us each; the src side (section 5) |
| History gathers at h >= 393216: serial whole-mesh high_bw_all_gather at the first engram wait, no gather engine | +2.95 / +2.99 hbag, -1.10 / -0.67 engine (net +1.9 / +2.3 device); with real history +3.4 / +3.9 and -0.8 / -0.7 | **defect / missing single-path optimisation (GS.1)**: GE.1's packed engine takes only OwnedGroup items, and a one-segment chunk's history is a whole-mesh item. SINGLE_GATHER_ENGINE is never asked | layer 1 "engram_rows": 3 x `16384x320 u8 -> 524288x320 u8`, 1.01-1.10 ms each; the single path with SINGLE_GATHER_ENGINE=off runs exactly these (high_bw_all_gather 4.75 / 4.97 vs 1x8k 5.06 / 5.01, section 5) |
| ops beside the gather engine on the single path (rope, grouped_matmul, sparse_sdpa, layer_send, mhc_post at 1M) | -1.2..-1.3 (1x8k faster) | inherent to hiding: the engine's sends share DRAM / NoC with the attention phases | only at 1M, where the single engine runs; the same ops are equal at 51,200 |
| host: one readback (ids_from_input) instead of one per SP row; the engram job starts earlier | wall -1.0..-6.0 (1x8k better) | single-path host defect (a), not packed | cProfile: `_host_ids` 2.0-3.7 ms vs `ids_from_input` 0.7-1.2 ms; `_wait_job` 4.0-5.9 vs 2.4-3.1 ms (51,200) |
| everything else (calls 664 -> 684 = the 20 all_to_alls; no extra syncs; same grids) | within +-0.3 | - | the top-k (0.64 ms), the engram rows' ops and the attention ops are the same calls on the same cores in both |

The suspects the brief named, checked:
- A gather-hide region whose gather serialises: yes, the 1x8k history gathers above at >= 393216; below that, both
  paths run the same P.75 serial prefetch.
- Work squeezed onto the 11 x 10 sub-device: no for 1x8k (the single path's attention steps, the same programs and
  grids). For multi-segment chunks see CC.1 (the region covers).
- A slower top-k / block-select route: no. topk_large_indices 0.64 ms and block_gather 0.95 in both.
- Per-segment engram rows at long context: no. The engram ops (engram_kv all_to_all 150-175 us x 2, the rows'
  gather) are the same; "engram_rows" is larger only by the history gathers booked there.
- Extra launches / syncs: 20 calls (the all_to_alls), no syncs.
- GS.1's gather engine: the packed path lacks it for a whole-mesh segment (item 2).

## 4. Per-segment overheads (1x8k -> 2x4k / 4x2k / 4x1792s / 8x1k)

Real history, steady (resumed within 0.5 ms unless noted); ms a chunk, slowest chip.

| item | 51200: 1x8k / 4x2k / 8x1k | 1M: 1x8k / 4x2k / 8x1k | kind |
|---|---|---|---|
| index-key history decodes (unpack_fp8_rows, one per segment history and source) | 0.14 / 0.57 / 1.15 | 0.92 / 4.00 / 7.97 | **inherent** (n histories of h each: n x the rows; each chip decodes its segment's whole history over 32 / n chips). Fewer only by keeping decoded keys across chunks (PK8.2) |
| history packs (ckv_bfp4_rows, one per segment history and source) | 0.12 / 0.50 / 1.00 | 0.49 / 1.96 / 3.96 | **inherent** (per history) |
| ring_indexer_score | 1.45 / 1.65 / 1.68 | 21.46 / 22.20 / 22.20 | inherent (n histories scored; the lanes ring) |
| owned history / key sends + the derive (chunk_program) | 0.13 / 2.24 / 2.47 | 0.13 / 0.68 / 0.62 | the sends (130-220 us each in history_gather / indexer_keys) run on the gather column. Whether they are exposed is not readable from rt sums (K-83). At 1M the GE engine takes them (gather_engine 0.67 / 0.34) |
| snapshot send (layer_send in ffn_residual, every segment's 128-row snapshot to every chip's slab) | 0.87 / 2.10 / 3.47 | 0.76 / 2.31 / 2.92 | **missed optimisation** (PK8.2's open item): the fan-out grows with segments |
| glued window send (layer_send in attn_region) | (window send 1.17 in q_a / indexer_topk) / 0.76 / 1.16 | 1.41 / 1.05 / 1.24 | fixed by PK8.2 (GLUED_CARRY_CHIPS); flat now |
| per-segment served writes (update_padded_kv_cache) | 0.05 / 0.19 / 0.38 | 0.05 / 0.19 / 0.35 | missed optimisation: one call a segment and config (8 -> 32 -> 64 calls); a multi-target call batches them |
| row masks of the glued path (multiply: attn_region 20 x 256x512, compressor 8) | 0.11 / 0.34 / 0.34 | same | fixed per multi-segment chunk (not per segment) |
| embedding gathers of the glued tables (compressor / q_a rope rows) | 0.08 / 0.18 / 0.31 | same | grows with the id table (1x1024 -> 1x4096 -> 1x8192 u32); small |
| slices of per-segment rows (compressor) | 0.03 / 0.08 / 0.17 | same | per segment, small |
| MoE head / dispatch / combine | 37.7 / 37.5 / 36.9 (51,200) | 35.6 / 33.6 / 34.3 | equal within noise; the order (MOE_HEAD_ORDER=free) all_to_all is in every packing (item 1) |
| sparse_sdpa (kv_lanes, one call a layer) | 9.76 / 10.79 / 11.39 | 9.10 / 8.73 / 8.68 | +1.0 / +1.6 at 51,200: the lane path's fixed cost at short histories; equal at 1M |
| host: ttnn calls a chunk | 684 / 787 / 895 | 696 / 832 / 935 | ~+100 calls a 4-segment and +210 an 8-segment chunk at ~50 us (DS41-327); begin_packed 0.9 -> 2.2 -> 3.2 ms (51,200) and 0.9 -> 3.2 -> 4.6 ms (1M) |

The same overheads inflate every multi-segment packing in proportion to the segment count: layer_send 2.0 (2x4k) /
2.8 / 4.0 (4x1792s) / 4.5 ms, update_padded_kv_cache 0.09 / 0.19 / 0.23 / 0.37 ms. 2x4k already pays the owned
sends and masks (chunk_program 2.3 ms, multiply 0.34 ms at 51,200). 1x8k pays none of them: one segment takes the
per-segment single path.

## 5. A/B sides (one load, real history; call-time switches)

| case | kind | history | side | wall base -> side | device base -> side |
|---|---|---|---|---|---|
| 1x8k | steady | 51200 | MOE_HEAD_ORDER=source | 93.5 -> 92.8 | 82.79 -> 81.71 (-1.09) |
| 1x8k | resumed | 51200 | source | 102.6 -> 94.4 | 83.90 -> 82.94 (-0.96) |
| 1x8k | steady | 1024000 | source | 122.8 -> 121.0 | 106.12 -> 105.48 (-0.64) |
| 1x8k | resumed | 1024000 | source | 122.9 -> 122.5 | 106.33 -> 106.62 (+0.29) |
| 4x2k | steady / resumed | 51200 | source | 100.2 -> 100.2 / 100.1 -> 104.3 | -0.92 / -1.17 |
| 4x2k | steady / resumed | 1024000 | source | 127.3 -> 126.9 / 126.0 -> 126.8 | -0.80 / +0.38 |
| 4x1792s | steady / resumed | 51200 | source | 110.4 -> 101.0 / 100.6 -> 100.9 | -0.69 / -1.48 |
| 4x1792s | steady / resumed | 1024000 | source | 130.9 -> 128.9 / 129.7 -> 128.8 | -0.89 / -4.84 |
| 8x1k | steady / resumed | 51200 | source | 105.7 -> 105.0 / 105.5 -> 103.5 | -0.88 / -0.90 |
| 8x1k | steady / resumed | 1024000 | source | 135.8 -> 135.2 / 135.8 -> 133.7 | -1.15 / -0.67 |
| single_slot | steady / resumed | 51200 | SINGLE_GATHER_ENGINE=off | 99.9 -> 94.8 / 97.6 -> 101.3 | -0.23 / +0.17 (the engine does not run below 917504) |
| single_slot | steady / resumed | 1024000 | SINGLE_GATHER_ENGINE=off | 125.2 -> 123.0 / 127.2 -> 124.8 | +0.77 / +2.09 |

- MOE_HEAD_ORDER=source: device -0.6..-1.2 ms in 18 of 20 cells, every packing. The timing side only: source order on
  a multi-segment chunk gives placement-dependent bits (DS41-339), so it is not a fix as is.
- SINGLE_GATHER_ENGINE=off on the single path at 1M: device +0.8 / +2.1 ms (the engine hides that much), but walls
  -2.2 / -2.4 ms. Here the engine's host work cost more than it hid. GS.1 measured the opposite (+2.0 ms wall gain at
  8192 / 1M). The wall value of giving 1x8k the engine is therefore uncertain (0 to ~2 ms).
- Walls in this pass are noisy (spread up to 48 ms in some cells, host-heavier at 1M with real history: every path's
  wall - device rose 5-9 ms while device stayed flat). The main-thread cProfile does not show a Python function that
  grows with the history. ttnn dispatch time rose (44 -> 46-57 ms) and `sync` rose, so the cause is not in the model's
  Python. An open item for a host study, not packed specific.

## 6. Proposed packed-path fixes (ranked by expected saving per chunk)

1. **The free-order shared-expert move without the extra all_to_all (moe_head fork).** The head already reduces the
   shared expert by columns in a fixed order. Have it write the owner rows directly (the all_to_all's permutation as
   the reduce's destination map), or run the move inside the combine's tail.
   - Saving: ~0.9-1.2 ms device, every packed chunk at every history, all packings, 1x8k included.
   - Risk: medium. A kernel change in the ds41 moe_block fork. The glued oracle's bit-identity (packed == alone across
     placements) must hold. Cheap alternative, 1x8k only (~1 ms): take the source order when the chunk has one
     segment, because its placement is fixed. That keeps bits placement-independent, but a request's bits then differ
     between a one-segment chunk and a packed one (1 bf16 ulp, as they already differ from the single path).
2. **GS.1's single gather engine for a whole-mesh segment.** At h >= the engine threshold, let `gather_hide.Hide`
   send a one-segment chunk's whole-mesh history items through `single_gather` (or give GE.1's engine a whole-mesh
   item kind) instead of the serial engram-wait prefetch.
   - Saving: device ~1.9-3.0 ms rt-summed at 1M, wall 0 to ~2 ms (GS.1 +2.0 at 8192 / 1M; this run's single A/B
     -2.3 ms). Only at h >= 393216 (packed threshold) or 917504 (single threshold).
   - Risk: low-medium. Both programs are already warmed. Measure walls over many runs before keeping it.
3. **Snapshot send fan-out (ffn_residual layer_send).** Send each segment's 128-row served snapshot only to the chips
   that read it (the next chunk's carry chips + the server's read-back layout) instead of every chip's slab.
   - Saving: 4x2k ~0.6-1.5 ms, 8x1k ~1.2-2.6 ms (2.10-2.31 / 2.92-3.47 vs 0.76-0.87 ms one-segment), every history.
   - Risk: medium. The served snapshot layout is part of the serving contract (decode reads it): a contract change.
4. **Per-segment served writes and history packs in one multi-target call** (update_padded_kv_cache 32 / 64 calls,
   ckv_bfp4_rows, the per-segment slices).
   - Saving: device ~0.1-0.3 ms; host ~25-50 us a call saved (4x2k ~-50 calls, 8x1k ~-110) = ~1.5-5 ms of enqueue,
     visible where the chunk is host-bound (8x1k: sync wait 7.8-10 ms of a 105 ms wall).
   - Risk: low-medium. Fork option on update_padded_kv_cache / ckv_bfp4_rows (a target list).
5. **The owned history / key sends at short histories (chunk_program ~2.1-2.5 ms rt-summed at 51,200, 2+ segments).**
   First measure their exposure with device-clock stamps (the walls' gather probe, GZ.1's method). Only the exposed
   part can be saved, possibly by the GE engine below 393216 (GE.1 measured its host cost too high there).
   - Saving: unknown, <= 2 ms.
   - Risk: low (a measurement first).

Not packed, but in PL.3's comparison and in every serving chunk:

6. **sparse_sdpa with a capacity-sized history buffer** (+1.3..2.3 ms at 51,200 on both serving paths). Isolate with
   the op-level probe above. Then fix it in the sdpa fork's reader, or gather into a buffer sized by the chunk's
   history.
7. **The single serving entry's readback** (`adapter._host_ids`: one to_torch per SP row, 2.0-3.7 ms before the
   engram job starts). Read once as `ids_from_input` does, or start the engram job from the engine's prev window.
   Saving: ~1.5-3 ms of exposed host per single chunk.
8. **Measure the single path as it serves.** The single ladder (test_skip_positions) runs a private state that no
   server uses: its history buffer is h + chunk rows, and it has no readback and no served-slot writes. It
   under-reports the served single chunk by 1.9-3.5 ms device and 5-10 ms wall. Compare packed against the serving
   entry (`runtime.prefill_chunk` / `_run`), or size the private state like a slot.

## 7. Method notes and limits

- One load, `SP._runtime` (the serving runtime, 8 slots at the walls' capacity). single_priv = test_skip_positions'
  `_point` loop. single_slot = `runtime._run(acks=False)` on slot 0 with the engine input made before the clock.
  Packed = ladder_common's harness chunk (segments rotated each run, `PD.run_chunk`). Every call is tagged with its
  layer (model.layer wrapped), so ops match by (layer, op) across paths whatever their sections.
- Device times are the real-time profiler's (F155): per program start to end at dispatch, summed on the slowest
  chip. With gather-hide sub-devices, concurrent programs are booked as nothing or as the overlap (K-83), so the
  rt-summed "device" of chunks whose gathers run beside compute overstates their cost. This is why 1x8k is +1.7 ms
  "device" but -2.6 ms wall at 1M. Walls (medians) are the judge. No device-profiler run was made: it needs another
  device open and model load (owner rule 2026-11-19).
- The per-chip busy union equals the per-chip sum in every run: the rt records of one chip never overlap, which
  matches K-83's mechanism.

## Re-run

    BRINGUP_CHUNK=8192 <PL.3's packed switches> PK1_POS=51200,1024000 \
        python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd \
        "scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_pk1_single_vs_packed.py"
    # real history + A/B sides:
    PK1_FILL=priv,slots PK1_CASES=single_priv,single_slot,1x8k,4x2k,4x1792s,8x1k PK1_CPROF=none \
    PK1_SIDES=engoff:SINGLE_GATHER_ENGINE=off@single_slot,src:MOE_HEAD_ORDER=source@1x8k/4x2k/4x1792s/8x1k
