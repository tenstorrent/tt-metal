# SR.2: forensic breakdown of the 4-bit served compressed KV against the 16-bit path

OWNER 2026-12-21. Here 4-bit means COMPRESS_KV_SERVED=bfp4_rows and 16-bit means COMPRESS_KV_SERVED=bf16. Both run
on HEAD 435f498381d, which includes RG.1, PW.1 and SR.1. No model code was changed in this step.

## Conclusion

The 4-bit served KV is **at parity or faster in every measured cell**: in wall time (clean, interleaved, paired) and in
device time. Nowhere is 4-bit slower beyond the spread. As the brief says for that case, **nothing is changed**.

- **Device.** 4-bit is faster in all 5 cells: -0.36 to -1.37 ms a chunk (difference of medians). Zero is outside the
  paired IQR in every cell.
- **Wall.** 4-bit is faster beyond the spread at single@131k (-1.02 ms) and 8x1k@1M (-1.12). The other 3 cells are at
  parity, with zero inside the paired IQR: 4x2k@131k +0.03, 4x2k@1M -0.24, single@1M -0.38.
- **Where device time is gained.** At 4x2k@1M the record copy costs 0.818 ms a chunk, against 1.441 ms for the
  16-bit pack it replaces. The compressor section also gets cheaper: 2.36 -> 1.87 ms, from the PW.1 write path. The
  copy is a byte move at 150 GB/s read + write a chip; the pack reads 3.2x the bytes and runs at 179 GB/s.
- **The one place 4-bit costs more: host launch time in the packed cells.**
  - The 4-bit-only ops take +0.76 ms of host a chunk at 4x2k@1M. 1.02 ms of it is the 4 `ttnn.mesh_partition`
    calls of `packed_glued.GluedCall._compress` (PW.1).
  - Wall minus device grows by +0.87 ms there.
  - The device saving (1.11 ms) is larger, so the wall stays at parity.
  - This is a measured opportunity, not a regression. It is listed in section 5 and not changed (brief).
- **The SR.1 "drain" numbers.** SR.1 reported the drain at 1.23 / 1.08 ms for 4-bit against 0.63 / 1.14 for 16-bit.
  Those numbers are not drain time.
  - They are the real-time profiler's bookings of `bringup.gather_engine` programs in the `history_gather` section,
    mostly the region-launch programs on the gather sub-device.
  - That profiler cannot time a program on the second sub-device (K-83, DS41-331). In this data the same layer-0
    region record reads anywhere from 0.001 to 0.68 ms, in both formats (section 2, "engine_region L0" IQR).
  - The real drains, read from device-clock stamps, are 0.014 ms each at 4x2k@1M in both formats (section 4).
  - The engine time not hidden behind compute is 0.492 ms (16-bit) against 0.489 ms (4-bit) a chunk at 4x2k@1M
    (stamps-only pass, medians of 12).

## Setup (all in one model load a pass, both formats' KV caches allocated together)

- **Harness.** `tests/perf/test_sr2_forensic.py`, whose body is `tests/perf/sr2_lib.py`. It reuses SR.1's
  harness, but here both formats' KV caches and states are allocated once, each inside its own switch, and stay
  allocated together. Every cell runs the two formats interleaved, A B / B A by round, so neither side always runs
  first.
- **Rounds.** Each cell runs 12 clean wall rounds and then 12 real-time profiled rounds a side. A round is the real
  previous chunk untimed, then the timed chunk.
- **Warm-up and builds.** Warm-up runs until no program is built and the walls settle. During the measured rounds
  program-cache misses are refused, and the cache entries before / after are equal in every cell (in
  `summary.json`).
- **Load.** Layers 0-20 under DECODER_SKIP=decode, 8x4 Blackhole, BRINGUP_CHUNK=8192, the gate's packed env
  (`/scratch/dnijemcevic/sr2/env.txt`).
- **Cells.**
  - `4x2k`: ChunkDescriptor.packed, 4 x 2048.
  - `8x1k`: GluedChunk, 8 x 1024.
  - `single`: ChunkDescriptor.single, 8192 tokens, PACKED=off. This is the single-request path with
    single_gather's engine at 1M (SINGLE_GATHER_ENGINE_MIN_HIST 917504).
  - Note: SR.1's "1x8k" was a one-segment GluedChunk on the packed path, not this path.
- **Device-clock stamps** (gather_hide.Stamps; history_gather.TRACE on): the engine's timeline.
  - Pass A runs stamps only, without the profiler: 12 rounds a side, host paced as in a clean run.
  - Pass B runs stamps inside profiled runs: 10 rounds a side.
  - The stamps cover every engine region (start / own end / compute end / gather end), every deadline drain, and,
    from the test's wrappers, the record copy, the 16-bit pack, every sparse_sdpa and every layer start.
- **Raw data**, enough to recompute every number below:
  - `/scratch/dnijemcevic/sr2/base`: per profiled run one gz json with every call (ids, op, section, host ns, kind
    label, rows) and every program's real-time record a chip (start, end, ns), plus `summary.json` (every wall,
    device total and cache check).
  - `/scratch/dnijemcevic/sr2/stamps_noprof` and `/scratch/dnijemcevic/sr2/stamps`: the stamp clocks a chip.
  - Tables: `python models/demos/deepseek_v41_flash_d_p/tests/perf/sr2_analyze.py /scratch/dnijemcevic/sr2/base
    --stamps /scratch/dnijemcevic/sr2/stamps_noprof --stamps /scratch/dnijemcevic/sr2/stamps`, written to
    `/scratch/dnijemcevic/sr2/all_tables.md`, with the json in `base_analysis.json`.
  - Resident logs: `resident/logs/20261221-201831.run0.log` (base), `20261221-202303` / `20261221-202800` (pass B),
    and the pass A log.
- **Definitions.**
  - device: the slowest chip's sum of program time a chunk (testing/profiler rt).
  - op row: an op's programs summed per chip over its calls, then the slowest chip.
  - spread: the 25-75 % IQR.
  - paired: 4-bit run minus 16-bit run of the same round.

## 1. Cell results (ms a chunk: median [min, max] and IQR p25-p75; 12 runs a side)

| cell | wall 16-bit | wall 4-bit | wall: diff of medians; paired med [IQR] | device 16-bit | device 4-bit | device: diff of medians; paired med [IQR] | verdict |
|---|---|---|---|---|---|---|---|
| 4x2k_p131072 | 86.95 [85.85, 120.51] 86.42-88.12 | 86.98 [86.71, 114.69] 86.75-87.69 | +0.03; +0.11 [-1.37, +0.78] | 77.39 [76.79, 78.12] 77.05-77.88 | 77.02 [76.37, 77.44] 76.82-77.23 | -0.38; -0.52 [-0.67, -0.20] | wall: parity (0 inside paired IQR); device: 4-bit faster |
| 4x2k_p1024000 | 102.16 [101.65, 125.69] 101.89-102.45 | 101.93 [101.12, 194.19] 101.67-102.27 | -0.24; -0.19 [-0.75, +0.28] | 91.96 [91.69, 92.92] 91.86-92.17 | 90.85 [90.35, 91.97] 90.62-91.11 | -1.11; -1.21 [-1.53, -0.95] | wall: parity (0 inside paired IQR); device: 4-bit faster |
| single_p131072 | 84.45 [83.61, 108.01] 84.22-85.21 | 83.44 [82.63, 98.27] 82.99-84.29 | -1.02; -0.86 [-1.24, -0.25] | 75.71 [75.47, 76.13] 75.63-75.75 | 75.35 [74.90, 75.62] 75.18-75.44 | -0.36; -0.30 [-0.42, -0.26] | wall: 4-bit faster; device: 4-bit faster |
| single_p1024000 | 97.03 [96.63, 127.91] 96.76-97.95 | 96.65 [95.96, 120.65] 96.41-99.46 | -0.38; -0.42 [-1.38, +2.44] | 89.06 [88.77, 89.51] 88.91-89.08 | 88.29 [87.90, 88.82] 88.05-88.54 | -0.76; -0.75 [-1.01, -0.55] | wall: parity (0 inside paired IQR); device: 4-bit faster |
| 8x1k_p1024000 | 109.43 [108.77, 117.90] 109.15-109.80 | 108.31 [107.68, 113.24] 108.01-108.48 | -1.12; -1.28 [-1.69, -0.78] | 98.57 [97.91, 100.14] 98.33-98.72 | 97.20 [96.12, 99.21] 96.96-97.52 | -1.37; -1.44 [-1.67, -0.91] | wall: 4-bit faster; device: 4-bit faster |


The wall maxima, for example 194.19 at 4x2k@1M for 4-bit, are single host stalls. Each appears in one run. They are
why the ledger's wall difference of means differs from the medians.

## 2. Inventory: every code path RG.1, PW.1 and SR.1 changed (`git show b1b3053db7d 2be1b2843f3 6c3e5d75ba9`)

Lines are HEAD's. In the path column, "single" means the single-request chunk and "packed" means 4x2k / 8x1k. 1M means
the gather-engine histories; 131k is the serial or owned path.

| commit | function (file:line) | before -> after | runs on |
|---|---|---|---|
| PW.1 | settings `COMPRESS_KV_SERVED` (tt/settings.py:195) | default bf16 -> bfp4_rows | every path |
| PW.1 | `own_records` (tt/compressor.py:224), `TtCompressor.records` (:1545) | new: mask a chip's own compressed rows (`tables.mask_local`), encode once to 320 B records (`ds41.ckv_bfp4`, dm grid) | every chunk, layers 2 / 8 / 14 (compressor) |
| PW.1 | `TtCompressor.write` (:1514) | bf16: gather rows over SP, then embedding and cache write; 4-bit: `records` + `TtServedRows.write_records` | single, every history |
| PW.1 | `TtServedRows.write_records` (:909) | new: start % S == 0 puts the own block as is; otherwise `all_gather` of the records over SP (320 B a row) + `record_rows` | single |
| PW.1 | `record_rows` (:249), `_write_gathered_records` (:894), `write` uint8 branch (:857) | new: server-order gather of whole records (`ds41.embedding` index_stride = r, uint8), then `update_padded_kv_cache` | single, packed |
| PW.1 | `lanes_ok` (:929), `write_lanes` (:944), `_lane_rows` (:1012), `_write_lanes_window` (:1030), `_write_lanes_multi` (:1075) | record caches refused -> written as records rows (`record_rows`) | packed |
| PW.1 | `GluedCall._compress` (tt/packed_glued.py:758, :772) | bf16: gather ckv over SP, mask, to_rm. 4-bit: `ttnn.mesh_partition` of the keep, multiply own rows, `own_records`, gather records over SP | packed |
| PW.1 | `TtCompressor._write_from` (:1584), `_rotate` (:1567) | replay: records gathered, rotated by page copies, written at lo | resumed chunks only (not in these cells) |
| PW.1 | `TtServedRows.__init__` (`own_iota`, :239) | load-time iota for the own-row mask | state build |
| PW.1 | fork `ds41/embedding` | `index_stride` + uint8 ROW_MAJOR weights | packed, single |
| RG.1 | `_pack` (tt/history_gather.py:384) | 4-bit: early return `_copy_records` (before: asserted, DS41-594) | single at 1M (single_gather._pack), owned single entries |
| RG.1 | `_copy_records` (:431) | new: copy the slab's records as they are into the record buffer (one `page_copy_many`) | single 1M, packed every history |
| RG.1 | `_pack_targets` (:468) | 4-bit entries go to `_copy_records`, not `ckv_bfp4_rows_targets` | packed (owned_prepare, owned_tails_prepare) |
| SR.1 | `_copy_records` (:431) | `page_copy_many(segs)` on page_copy's 4 cores -> `page_copy_many(segs, grid=dm_grid)` | as RG.1 |
| SR.1 | `page_copy_many` / `_many` (tt/page_copy.py:166 / :190), `MAX_SEGS` (:161) | `grid=`: the rectangle from (0, 0); 32 segment slots, so one program serves every layout | as RG.1 |
| SR.1 | fork `ds41/chunk_program` PAGE_MULTI (page_multi.cpp, factory) | optional grid consts; the segments' args as common runtime args | as RG.1 |

Unchanged by these commits and identical in both formats: the owned send (`history_gather._owned_send`), the gather
engine's kernels and table, the bytes those move (320 B records from the record buffer `loc` in both formats), the
index keys, and sparse_sdpa's read of the gathered records.

Paths in the measured cells:
- Steady chunks only; the resumed replay is not measured here.
- At 131k the single path takes P.75's serial prefetch. 16-bit packs and then gathers; 4-bit gathers the slab's records
  directly (`prefetch_prepare`, history_gather.py:628) and does no copy.
- At 1M the single path takes the engine (copy, or pack, then the walk).
- 4x2k / 8x1k: owned_prepare (copy, or pack) at layer 0, then the engine at 1M or the owned sends at 131k.

## 3. Per op, both formats, per cell

Each table lists every op that exists in one format only, plus every op whose median differs beyond its own spread
(marked **). The time columns:
- calls: a chunk.
- ms a call and ms a chunk: slowest chip, median [IQR].
- host ms: the call's own host time from the profiled runs (median of 12; the profiler's description work is outside
  the timed span).


#### 4x2k_p1024000

| op (section \| op shape) | side | calls | ms a call | ms a chunk med [IQR] | host ms a chunk |
|---|---|---|---|---|---|
| attention | 16-BIT PACK (bringup.ds41.ckv_bfp4_rows_targets) | bf16 | 3 | 0.4803 | 1.441 [1.403-1.450] | 0.287 |
| attention | RECORD COPY (chunk_program PAGE_MULTI, dm grid) | bfp4_rows | 3 | 0.2725 | 0.818 [0.815-0.821] | 0.562 |
| compressor | bringup.ds41.high_bw_all_gather 512x512 bf16 · 4096x512 bf16 | bf16 | 3 | 0.0552 | 0.166 [0.163-0.167] | 0.174 |
| compressor | bringup.ds41.high_bw_all_gather 1024x512 bf16 · 8192x512 bf16 | bf16 | 1 | 0.1002 | 0.100 [0.098-0.100] | 0.056 |
| compressor | untilize_with_unpadding 4096x512 bf16 | bf16 | 3 | 0.0321 | 0.096 [0.096-0.097] | 0.395 |
| compressor | bringup.ds41.high_bw_all_gather 512x320 u8 · 4096x320 u8 | bfp4_rows | 3 | 0.0309 | 0.093 [0.092-0.099] | 0.177 |
| compressor | reshape 4096x512 bf16 | bf16 | 3 | 0.0259 | 0.078 [0.077-0.078] | 0.162 |
| compressor | multiply 4096x512 bf16 · 4096x1 bf16 | bf16 | 3 | 0.0249 | 0.075 [0.074-0.075] | 0.332 |
| compressor | bringup.ds41.ckv_bfp4 512x512 bf16 · 512x320 u8 | bfp4_rows | 3 | 0.0243 | 0.073 [0.073-0.073] | 0.286 |
| compressor | 16-BIT PACK (bringup.ds41.ckv_bfp4_rows_targets) | bf16 | 3 | 0.0220 | 0.066 [0.066-0.066] | 0.238 |
| compressor | bringup.ds41.embedding 1x4096 u32 · 8192x256 bf16 | bf16 | 3 | 0.0202 | 0.061 [0.061-0.061] | 0.269 |
| compressor | untilize_with_unpadding 8192x512 bf16 | bf16 | 1 | 0.0533 | 0.053 [0.053-0.054] | 0.063 |
| compressor | multiply 8192x512 bf16 · 8192x1 bf16 | bf16 | 1 | 0.0500 | 0.050 [0.050-0.050] | 0.092 |
| compressor | bringup.ds41.high_bw_all_gather 1024x320 u8 · 8192x320 u8 | bfp4_rows | 1 | 0.0453 | 0.045 [0.045-0.045] | 0.046 |
| compressor | reshape 4096x256 bf16 | bf16 | 3 | 0.0131 | 0.039 [0.039-0.039] | 0.225 |
| compressor | bringup.ds41.embedding 1x4096 u32 · 4096x320 u8 | bfp4_rows | 3 | 0.0116 | 0.035 [0.035-0.035] | 0.243 |
| compressor | bringup.ds41.embedding 1x4096 u32 · 8192x512 bf16 | bf16 | 1 | 0.0252 | 0.025 [0.025-0.025] | 0.083 |
| compressor | bringup.ds41.ckv_bfp4 1024x512 bf16 · 1024x320 u8 | bfp4_rows | 1 | 0.0251 | 0.025 [0.025-0.025] | 0.089 |
| compressor | bringup.ds41.embedding 1x4096 u32 · 8192x320 u8 | bfp4_rows | 1 | 0.0189 | 0.019 [0.019-0.019] | 0.080 |
| compressor | bringup.ds41.update_padded_kv_cache_targets 24x1x16384x512 bf16 · 2048x512 bf16 | bf16 | 3 | 0.0056 | 0.017 [0.017-0.017] | 0.278 |
| compressor | multiply 512x512 bf16 · 512x1 bf16 | bfp4_rows | 3 | 0.0051 | 0.015 [0.015-0.015] | 0.286 |
| compressor | bringup.ds41.update_padded_kv_cache_targets 24x1x16384x320 u8 · 2048x320 u8 | bfp4_rows | 3 | 0.0050 | 0.015 [0.015-0.015] | 0.146 |
| compressor | RECORD COPY (chunk_program PAGE_MULTI, dm grid) | bfp4_rows | 3 | 0.0036 | 0.011 [0.011-0.011] | 0.387 |
| compressor | multiply 1024x512 bf16 · 1024x1 bf16 | bfp4_rows | 1 | 0.0089 | 0.009 [0.009-0.009] | 0.089 |
| compressor | bringup.ds41.update_padded_kv_cache_targets 8x1x32768x512 bf16 · 4096x512 bf16 | bf16 | 1 | 0.0080 | 0.008 [0.008-0.008] | 0.042 |
| compressor | bringup.ds41.update_padded_kv_cache_targets 8x1x32768x320 u8 · 4096x320 u8 | bfp4_rows | 1 | 0.0068 | 0.007 [0.007-0.007] | 0.047 |
| compressor | mesh_partition 4096x1 bf16 | bfp4_rows | 3 | 0.0014 | 0.004 [0.004-0.004] | 0.817 |
| experts | bringup.ds41.moe_block.moe_head 1024x1280 bf16 · 2657280x32 bf16 ** | bf16 | 20 | 0.3174 | 6.348 [6.298-6.457] | 2.447 |
| experts | bringup.ds41.moe_block.moe_head 1024x1280 bf16 · 2657280x32 bf16 ** | bfp4_rows | 20 | 0.3068 | 6.136 [6.057-6.237] | 2.486 |
| indexer | mesh_partition 1024x64 bf16 ** | bf16 | 2 | 0.0622 | 0.124 [0.027-0.135] | 0.305 |
| indexer | mesh_partition 1024x64 bf16 ** | bfp4_rows | 2 | 0.0067 | 0.013 [0.003-0.039] | 0.310 |
| sum of the rows above (medians) | | | | bf16 8.747 / bfp4_rows 7.318 | |

#### single_p1024000

| op (section \| op shape) | side | calls | ms a call | ms a chunk med [IQR] | host ms a chunk |
|---|---|---|---|---|---|
| attention | 16-BIT PACK (bringup.ds41.ckv_bfp4_rows) | bf16 | 3 | 0.0200 | 0.060 [0.060-0.060] | 0.087 |
| attention | bringup.ds41.chunk_program 24x1x16384x320 u8 · 256x320 u8 | bfp4_rows | 3 | 0.0083 | 0.025 [0.025-0.025] | 0.191 |
| attention | bringup.ds41.chunk_program 16384x320 u8 · 256x320 u8 | bf16 | 3 | 0.0075 | 0.022 [0.022-0.023] | 0.182 |
| compressor | bringup.ds41.high_bw_all_gather 512x512 bf16 · 4096x512 bf16 | bf16 | 3 | 0.0784 | 0.235 [0.215-0.252] | 0.290 |
| compressor | bringup.ds41.high_bw_all_gather 512x128 bf16 · 4096x128 bf16 ** | bf16 | 3 | 0.0293 | 0.088 [0.086-0.089] | 0.199 |
| compressor | bringup.ds41.high_bw_all_gather 512x128 bf16 · 4096x128 bf16 ** | bfp4_rows | 3 | 0.0437 | 0.131 [0.120-0.140] | 0.230 |
| compressor | bringup.ds41.high_bw_all_gather 1024x512 bf16 · 8192x512 bf16 | bf16 | 1 | 0.1039 | 0.104 [0.101-0.105] | 0.050 |
| compressor | untilize_with_unpadding 4096x512 bf16 | bf16 | 3 | 0.0320 | 0.096 [0.096-0.096] | 0.210 |
| compressor | reshape 4096x512 bf16 | bf16 | 3 | 0.0257 | 0.077 [0.077-0.077] | 0.157 |
| compressor | bringup.ds41.ckv_bfp4 512x512 bf16 · 512x320 u8 | bfp4_rows | 3 | 0.0243 | 0.073 [0.073-0.073] | 0.270 |
| compressor | untilize_with_unpadding 8192x512 bf16 | bf16 | 1 | 0.0532 | 0.053 [0.053-0.054] | 0.055 |
| compressor | bringup.ds41.high_bw_all_gather 1024x128 bf16 · 8192x128 bf16 ** | bf16 | 1 | 0.0384 | 0.038 [0.038-0.039] | 0.059 |
| compressor | bringup.ds41.high_bw_all_gather 1024x128 bf16 · 8192x128 bf16 ** | bfp4_rows | 1 | 0.0467 | 0.047 [0.044-0.048] | 0.046 |
| compressor | bringup.ds41.ckv_bfp4 1024x512 bf16 · 1024x320 u8 | bfp4_rows | 1 | 0.0252 | 0.025 [0.025-0.025] | 0.035 |
| compressor | bringup.ds41.embedding 1x1024 u32 · 8192x256 bf16 | bf16 | 3 | 0.0079 | 0.024 [0.024-0.024] | 0.240 |
| compressor | bringup.ds41.update_padded_kv_cache 24x1x16384x512 bf16 · 512x512 bf16 | bf16 | 3 | 0.0059 | 0.018 [0.018-0.018] | 0.290 |
| compressor | bringup.ds41.update_padded_kv_cache 24x1x16384x320 u8 · 512x320 u8 | bfp4_rows | 3 | 0.0057 | 0.017 [0.017-0.017] | 0.160 |
| compressor | reshape 1024x256 bf16 | bf16 | 3 | 0.0044 | 0.013 [0.013-0.013] | 0.194 |
| compressor | bringup.ds41.embedding 1x1024 u32 · 8192x512 bf16 | bf16 | 1 | 0.0097 | 0.010 [0.010-0.010] | 0.076 |
| engram_rows | 16-BIT PACK (bringup.ds41.ckv_bfp4_rows) | bf16 | 3 | 0.1597 | 0.479 [0.470-0.486] | 0.492 |
| engram_rows | RECORD COPY (chunk_program PAGE_MULTI, dm grid) | bfp4_rows | 3 | 0.1185 | 0.355 [0.347-0.382] | 0.527 |
| engram_rows | bringup.ds41.high_bw_all_gather 256x6144 bfp8 · 1024x6144 bfp8 ** | bf16 | 2 | 0.1204 | 0.241 [0.233-0.251] | 0.121 |
| engram_rows | bringup.ds41.high_bw_all_gather 256x6144 bfp8 · 1024x6144 bfp8 ** | bfp4_rows | 2 | 0.0644 | 0.129 [0.128-0.130] | 0.210 |
| engram_rows | concat 128x6144 bfp8 · 128x6144 bfp8 ** | bf16 | 2 | 0.0211 | 0.042 [0.041-0.046] | 0.128 |
| engram_rows | concat 128x6144 bfp8 · 128x6144 bfp8 ** | bfp4_rows | 2 | 0.0144 | 0.029 [0.028-0.029] | 0.169 |
| history_gather | gather_engine signal ** | bf16 | 7 | 0.0012 | 0.008 [0.008-0.008] | 0.468 |
| history_gather | gather_engine signal ** | bfp4_rows | 7 | 0.0071 | 0.050 [0.050-0.052] | 0.496 |
| sum of the rows above (medians) | | | | bf16 1.609 / bfp4_rows 0.881 | |

#### 8x1k_p1024000

| op (section \| op shape) | side | calls | ms a call | ms a chunk med [IQR] | host ms a chunk |
|---|---|---|---|---|---|
| attention | bringup.ds41.grouped_matmul 256x1280 bfp8 · 163840x256 bfp8 ** | bf16 | 20 | 0.2161 | 4.323 [4.294-4.332] | 2.504 |
| attention | bringup.ds41.grouped_matmul 256x1280 bfp8 · 163840x256 bfp8 ** | bfp4_rows | 20 | 0.2142 | 4.284 [4.273-4.293] | 2.328 |
| attention | 16-BIT PACK (bringup.ds41.ckv_bfp4_rows_targets) | bf16 | 3 | 0.8793 | 2.638 [2.634-2.646] | 0.276 |
| attention | RECORD COPY (chunk_program PAGE_MULTI, dm grid) | bfp4_rows | 3 | 0.5461 | 1.638 [1.635-1.641] | 0.529 |
| compressor | bringup.ds41.high_bw_all_gather 512x512 bf16 · 4096x512 bf16 | bf16 | 3 | 0.0574 | 0.172 [0.170-0.173] | 0.347 |
| compressor | bringup.ds41.embedding 1x8192 u32 · 8192x256 bf16 | bf16 | 3 | 0.0364 | 0.109 [0.109-0.109] | 0.259 |
| compressor | bringup.ds41.high_bw_all_gather 1024x512 bf16 · 8192x512 bf16 | bf16 | 1 | 0.1006 | 0.101 [0.100-0.101] | 0.096 |
| compressor | untilize_with_unpadding 4096x512 bf16 | bf16 | 3 | 0.0323 | 0.097 [0.096-0.097] | 0.175 |
| compressor | bringup.ds41.high_bw_all_gather 512x320 u8 · 4096x320 u8 | bfp4_rows | 3 | 0.0310 | 0.093 [0.092-0.094] | 0.148 |
| compressor | 16-BIT PACK (bringup.ds41.ckv_bfp4_rows_targets) | bf16 | 3 | 0.0258 | 0.077 [0.077-0.077] | 0.274 |
| compressor | reshape 4096x512 bf16 | bf16 | 3 | 0.0258 | 0.077 [0.077-0.078] | 0.168 |
| compressor | multiply 4096x512 bf16 · 4096x1 bf16 | bf16 | 3 | 0.0250 | 0.075 [0.075-0.075] | 0.276 |
| compressor | bringup.ds41.ckv_bfp4 512x512 bf16 · 512x320 u8 | bfp4_rows | 3 | 0.0243 | 0.073 [0.073-0.073] | 0.228 |
| compressor | reshape 8192x256 bf16 | bf16 | 3 | 0.0231 | 0.069 [0.069-0.070] | 0.233 |
| compressor | bringup.ds41.embedding 1x8192 u32 · 4096x320 u8 | bfp4_rows | 3 | 0.0210 | 0.063 [0.063-0.063] | 0.247 |
| compressor | untilize_with_unpadding 8192x512 bf16 | bf16 | 1 | 0.0535 | 0.054 [0.053-0.054] | 0.060 |
| compressor | multiply 8192x512 bf16 · 8192x1 bf16 | bf16 | 1 | 0.0506 | 0.051 [0.050-0.051] | 0.086 |
| compressor | bringup.ds41.embedding 1x8192 u32 · 8192x512 bf16 | bf16 | 1 | 0.0471 | 0.047 [0.047-0.047] | 0.086 |
| compressor | bringup.ds41.high_bw_all_gather 1024x320 u8 · 8192x320 u8 | bfp4_rows | 1 | 0.0452 | 0.045 [0.045-0.045] | 0.043 |
| compressor | bringup.ds41.embedding 1x8192 u32 · 8192x320 u8 | bfp4_rows | 1 | 0.0351 | 0.035 [0.035-0.035] | 0.081 |
| compressor | bringup.ds41.update_padded_kv_cache_targets 24x1x16384x512 bf16 · 4096x512 bf16 | bf16 | 3 | 0.0101 | 0.030 [0.030-0.031] | 0.261 |
| compressor | bringup.ds41.update_padded_kv_cache_targets 24x1x16384x320 u8 · 4096x320 u8 | bfp4_rows | 3 | 0.0089 | 0.027 [0.027-0.027] | 0.301 |
| compressor | bringup.ds41.ckv_bfp4 1024x512 bf16 · 1024x320 u8 | bfp4_rows | 1 | 0.0251 | 0.025 [0.025-0.025] | 0.103 |
| compressor | RECORD COPY (chunk_program PAGE_MULTI, dm grid) | bfp4_rows | 3 | 0.0066 | 0.020 [0.020-0.020] | 0.480 |
| compressor | multiply 512x512 bf16 · 512x1 bf16 | bfp4_rows | 3 | 0.0051 | 0.015 [0.015-0.015] | 0.275 |
| compressor | bringup.ds41.update_padded_kv_cache_targets 8x1x32768x512 bf16 · 8192x512 bf16 | bf16 | 1 | 0.0149 | 0.015 [0.015-0.015] | 0.045 |
| compressor | bringup.ds41.update_padded_kv_cache_targets 8x1x32768x320 u8 · 8192x320 u8 | bfp4_rows | 1 | 0.0126 | 0.013 [0.013-0.013] | 0.042 |
| compressor | multiply 1024x512 bf16 · 1024x1 bf16 | bfp4_rows | 1 | 0.0089 | 0.009 [0.009-0.009] | 0.091 |
| compressor | mesh_partition 4096x1 bf16 | bfp4_rows | 3 | 0.0014 | 0.004 [0.004-0.004] | 0.719 |
| indexer_keys | bringup.ds41.chunk_program 524288x128 bfp8 · 65536x128 bfp8 ** | bf16 | 3 | 0.0519 | 0.156 [0.153-0.160] | 0.429 |
| indexer_keys | bringup.ds41.chunk_program 524288x128 bfp8 · 65536x128 bfp8 ** | bfp4_rows | 3 | 0.0415 | 0.124 [0.124-0.127] | 0.435 |
| sum of the rows above (medians) | | | | bf16 8.091 / bfp4_rows 6.468 | |

#### 4x2k_p131072

| op (section \| op shape) | side | calls | ms a call | ms a chunk med [IQR] | host ms a chunk |
|---|---|---|---|---|---|
| attention | 16-BIT PACK (bringup.ds41.ckv_bfp4_rows_targets) | bf16 | 2 | 0.0767 | 0.153 [0.153-0.154] | 0.148 |
| attention | RECORD COPY (chunk_program PAGE_MULTI, dm grid) | bfp4_rows | 2 | 0.0325 | 0.065 [0.065-0.065] | 0.387 |
| compressor | bringup.ds41.high_bw_all_gather 512x512 bf16 · 4096x512 bf16 | bf16 | 3 | 0.0570 | 0.171 [0.166-0.172] | 0.445 |
| compressor | bringup.ds41.high_bw_all_gather 1024x512 bf16 · 8192x512 bf16 | bf16 | 1 | 0.1006 | 0.101 [0.100-0.101] | 0.095 |
| compressor | bringup.ds41.high_bw_all_gather 512x320 u8 · 4096x320 u8 | bfp4_rows | 3 | 0.0332 | 0.100 [0.099-0.100] | 0.201 |
| compressor | untilize_with_unpadding 4096x512 bf16 | bf16 | 3 | 0.0321 | 0.096 [0.096-0.097] | 0.270 |
| compressor | reshape 4096x512 bf16 | bf16 | 3 | 0.0258 | 0.078 [0.077-0.078] | 0.159 |
| compressor | multiply 4096x512 bf16 · 4096x1 bf16 | bf16 | 3 | 0.0248 | 0.074 [0.074-0.075] | 0.413 |
| compressor | bringup.ds41.ckv_bfp4 512x512 bf16 · 512x320 u8 | bfp4_rows | 3 | 0.0243 | 0.073 [0.073-0.073] | 0.374 |
| compressor | 16-BIT PACK (bringup.ds41.ckv_bfp4_rows_targets) | bf16 | 3 | 0.0220 | 0.066 [0.066-0.066] | 0.260 |
| compressor | bringup.ds41.embedding 1x4096 u32 · 8192x256 bf16 | bf16 | 3 | 0.0201 | 0.060 [0.060-0.060] | 0.245 |
| compressor | untilize_with_unpadding 8192x512 bf16 | bf16 | 1 | 0.0533 | 0.053 [0.053-0.054] | 0.059 |
| compressor | multiply 8192x512 bf16 · 8192x1 bf16 | bf16 | 1 | 0.0503 | 0.050 [0.050-0.051] | 0.086 |
| compressor | bringup.ds41.high_bw_all_gather 1024x320 u8 · 8192x320 u8 | bfp4_rows | 1 | 0.0452 | 0.045 [0.045-0.045] | 0.043 |
| compressor | reshape 4096x256 bf16 | bf16 | 3 | 0.0130 | 0.039 [0.039-0.039] | 0.209 |
| compressor | bringup.ds41.embedding 1x4096 u32 · 4096x320 u8 | bfp4_rows | 3 | 0.0119 | 0.036 [0.036-0.036] | 0.236 |
| compressor | bringup.ds41.embedding 1x4096 u32 · 8192x512 bf16 | bf16 | 1 | 0.0252 | 0.025 [0.025-0.025] | 0.079 |
| compressor | bringup.ds41.ckv_bfp4 1024x512 bf16 · 1024x320 u8 | bfp4_rows | 1 | 0.0251 | 0.025 [0.025-0.025] | 0.099 |
| compressor | bringup.ds41.embedding 1x4096 u32 · 8192x320 u8 | bfp4_rows | 1 | 0.0190 | 0.019 [0.019-0.019] | 0.081 |
| compressor | bringup.ds41.update_padded_kv_cache_targets 24x1x16384x512 bf16 · 2048x512 bf16 | bf16 | 3 | 0.0055 | 0.017 [0.017-0.017] | 0.359 |
| compressor | multiply 512x512 bf16 · 512x1 bf16 | bfp4_rows | 3 | 0.0051 | 0.015 [0.015-0.015] | 0.349 |
| compressor | bringup.ds41.update_padded_kv_cache_targets 24x1x16384x320 u8 · 2048x320 u8 | bfp4_rows | 3 | 0.0050 | 0.015 [0.015-0.015] | 0.177 |
| compressor | RECORD COPY (chunk_program PAGE_MULTI, dm grid) | bfp4_rows | 3 | 0.0037 | 0.011 [0.011-0.011] | 0.430 |
| compressor | multiply 1024x512 bf16 · 1024x1 bf16 | bfp4_rows | 1 | 0.0089 | 0.009 [0.009-0.009] | 0.091 |
| compressor | bringup.ds41.update_padded_kv_cache_targets 8x1x32768x512 bf16 · 4096x512 bf16 | bf16 | 1 | 0.0082 | 0.008 [0.008-0.008] | 0.043 |
| compressor | bringup.ds41.update_padded_kv_cache_targets 8x1x32768x320 u8 · 4096x320 u8 | bfp4_rows | 1 | 0.0068 | 0.007 [0.007-0.007] | 0.041 |
| compressor | mesh_partition 4096x1 bf16 | bfp4_rows | 3 | 0.0014 | 0.004 [0.004-0.004] | 0.594 |
| sum of the rows above (medians) | | | | bf16 0.992 / bfp4_rows 0.424 | |

#### single_p131072

| op (section \| op shape) | side | calls | ms a call | ms a chunk med [IQR] | host ms a chunk |
|---|---|---|---|---|---|
| attention | 16-BIT PACK (bringup.ds41.ckv_bfp4_rows) | bf16 | 3 | 0.0200 | 0.060 [0.060-0.060] | 0.088 |
| attention | bringup.ds41.chunk_program 24x1x16384x320 u8 · 256x320 u8 | bfp4_rows | 3 | 0.0083 | 0.025 [0.025-0.025] | 0.187 |
| attention | bringup.ds41.chunk_program 16384x320 u8 · 256x320 u8 | bf16 | 3 | 0.0076 | 0.023 [0.023-0.023] | 0.183 |
| compressor | bringup.ds41.high_bw_all_gather 512x512 bf16 · 4096x512 bf16 | bf16 | 3 | 0.0784 | 0.235 [0.225-0.253] | 0.193 |
| compressor | bringup.ds41.high_bw_all_gather 512x128 bf16 · 4096x128 bf16 ** | bf16 | 3 | 0.0288 | 0.086 [0.085-0.088] | 0.190 |
| compressor | bringup.ds41.high_bw_all_gather 512x128 bf16 · 4096x128 bf16 ** | bfp4_rows | 3 | 0.0505 | 0.152 [0.138-0.168] | 0.250 |
| compressor | bringup.ds41.high_bw_all_gather 1024x512 bf16 · 8192x512 bf16 | bf16 | 1 | 0.1085 | 0.108 [0.108-0.110] | 0.048 |
| compressor | untilize_with_unpadding 4096x512 bf16 | bf16 | 3 | 0.0320 | 0.096 [0.096-0.097] | 0.169 |
| compressor | reshape 4096x512 bf16 | bf16 | 3 | 0.0257 | 0.077 [0.077-0.078] | 0.172 |
| compressor | bringup.ds41.ckv_bfp4 512x512 bf16 · 512x320 u8 | bfp4_rows | 3 | 0.0243 | 0.073 [0.073-0.073] | 0.163 |
| compressor | untilize_with_unpadding 8192x512 bf16 | bf16 | 1 | 0.0532 | 0.053 [0.053-0.054] | 0.056 |
| compressor | bringup.ds41.high_bw_all_gather 1024x128 bf16 · 8192x128 bf16 ** | bf16 | 1 | 0.0382 | 0.038 [0.038-0.040] | 0.043 |
| compressor | bringup.ds41.high_bw_all_gather 1024x128 bf16 · 8192x128 bf16 ** | bfp4_rows | 1 | 0.0481 | 0.048 [0.047-0.051] | 0.045 |
| compressor | bringup.ds41.ckv_bfp4 1024x512 bf16 · 1024x320 u8 | bfp4_rows | 1 | 0.0252 | 0.025 [0.025-0.025] | 0.037 |
| compressor | bringup.ds41.embedding 1x1024 u32 · 8192x256 bf16 | bf16 | 3 | 0.0081 | 0.024 [0.024-0.024] | 0.548 |
| compressor | bringup.ds41.update_padded_kv_cache 24x1x16384x512 bf16 · 512x512 bf16 | bf16 | 3 | 0.0059 | 0.018 [0.018-0.018] | 0.262 |
| compressor | bringup.ds41.update_padded_kv_cache 24x1x16384x320 u8 · 512x320 u8 | bfp4_rows | 3 | 0.0057 | 0.017 [0.017-0.017] | 0.129 |
| compressor | reshape 1024x256 bf16 | bf16 | 3 | 0.0044 | 0.013 [0.013-0.013] | 0.220 |
| compressor | bringup.ds41.embedding 1x1024 u32 · 8192x512 bf16 | bf16 | 1 | 0.0099 | 0.010 [0.010-0.010] | 0.082 |
| engram_rows | bringup.ds41.high_bw_all_gather 24x1x16384x320 u8 · 532480x320 u8 | bfp4_rows | 3 | 0.1699 | 0.510 [0.509-0.511] | 0.162 |
| engram_rows | bringup.ds41.high_bw_all_gather 16384x320 u8 · 532480x320 u8 | bf16 | 3 | 0.1593 | 0.478 [0.475-0.480] | 0.151 |
| engram_rows | 16-BIT PACK (bringup.ds41.ckv_bfp4_rows) | bf16 | 3 | 0.0254 | 0.076 [0.076-0.076] | 0.082 |
| sum of the rows above (medians) | | | | bf16 1.397 / bfp4_rows 0.849 | |

### The record copy, the 16-bit pack and the engine launches: per layer, rows, cores, bytes, bandwidth

- **Cores** (quoted code):
  - The copy: `page_copy_many(segs, grid=g)`, `g = dm_grid(...)` or the whole compute grid (history_gather.py
    `_copy_records`). That is 12 x 10 = 120 cores outside a region, data movement only.
  - The 16-bit pack: `ckv_bfp4_rows_targets(..., max_grid=dm_grid())`, the same 120 cores.
  - The engine: "a home core and one port core a fabric direction and link ... on the gather sub-device's cores"
    (gather_engine.py:9), i.e. column 11.
- **Rows** are per chip and per chunk: the sum over the calls of each call's rows (`_copy_records` / `_pack_rows` /
  `ckv_bfp4_rows_targets` arguments).
- **Bytes.** The copy reads and writes 320 B a row. The pack reads 1024 B a row (bf16 x 512) and writes 320 B.

| cell | op | calls | rows a chip | bytes read + written a chip | ms a chunk | GB/s |
|---|---|---|---|---|---|---|
| 4x2k@1M | 16-bit pack (layer 0, 3 sources x 4 segments) | 3 | 192000 | 196.6 + 61.4 MB | 1.441 | 179 |
| 4x2k@1M | record copy | 3 | 192000 | 61.4 + 61.4 MB | 0.818 | 150 |
| 8x1k@1M | 16-bit pack | 3 | 384000 | 393.2 + 122.9 MB | 2.638 | 196 |
| 8x1k@1M | record copy | 3 | 384000 | 122.9 + 122.9 MB | 1.638 | 150 |
| single@1M | 16-bit pack | 3 | 48000 | 49.2 + 15.4 MB | 0.479 | 135 |
| single@1M | record copy | 3 | 48000 | 15.4 + 15.4 MB | 0.355 | 86 |
| 4x2k@131k | 16-bit pack (layers 1, 10) | 2 | 16384 | 16.8 + 5.2 MB | 0.153 | 143 |
| 4x2k@131k | record copy | 2 | 16384 | 5.2 + 5.2 MB | 0.065 | 160 |
| any | tails (layers 2 / 8 / 14): pack 512 rows vs copy 512 rows | 1 each | 512 | 0.52 + 0.16 vs 0.16 + 0.16 MB | 0.022 vs 0.004 | 31 vs 86 |

Every row of these per-layer tables comes from the real-time profiler. The engine_region / engine_signal rows of a
gather sub-device program are mis-booked (K-83). The stamps in section 4 are the engine's true timing.

#### 4x2k_p1024000: the record copy, the 16-bit pack, the gather engine (per kind and layer)

| side | item | calls | rows a chip | dev ms slowest chip med [IQR] | dev ms median chip | host ms |
|---|---|---|---|---|---|---|
| bf16 | engine_drain L14 | 2 | 0 | 0.026 [0.026-0.026] | 0.026 | 0.117 |
| bf16 | engine_drain L2 | 2 | 0 | 0.026 [0.026-0.026] | 0.026 | 0.124 |
| bf16 | engine_drain L8 | 2 | 0 | 0.026 [0.026-0.026] | 0.026 | 0.123 |
| bf16 | engine_ready | 3 | 0 | 0.004 [0.004-0.004] | 0.004 | 0.153 |
| bf16 | engine_region L0 | 2 | 0 | 0.253 [0.001-0.679] | 0.154 | 0.261 |
| bf16 | engine_region L1 | 1 | 0 | 0.001 [0.001-0.001] | 0.001 | 0.075 |
| bf16 | engine_region L10 | 1 | 0 | 0.013 [0.013-0.013] | 0.013 | 0.129 |
| bf16 | engine_region L14 | 1 | 0 | 0.056 [0.056-0.057] | 0.054 | 0.091 |
| bf16 | engine_region L2 | 3 | 0 | 0.039 [0.039-0.039] | 0.038 | 0.319 |
| bf16 | engine_region L3 | 1 | 0 | 0.005 [0.005-0.005] | 0.005 | 0.087 |
| bf16 | engine_region L4 | 1 | 0 | 0.005 [0.005-0.007] | 0.005 | 0.100 |
| bf16 | engine_region L5 | 1 | 0 | 0.013 [0.013-0.013] | 0.013 | 0.133 |
| bf16 | engine_region L6 | 1 | 0 | 0.013 [0.013-0.013] | 0.013 | 0.116 |
| bf16 | engine_region L7 | 1 | 0 | 0.013 [0.013-0.061] | 0.013 | 0.095 |
| bf16 | engine_region L8 | 3 | 0 | 0.149 [0.110-0.303] | 0.072 | 0.305 |
| bf16 | engine_region L9 | 1 | 0 | 0.009 [0.005-0.013] | 0.009 | 0.081 |
| bf16 | engine_signal | 17 | 0 | 0.067 [0.061-0.091] | 0.051 | 1.274 |
| bf16 | pack16 L0 rows64000 | 3 | 192000 | 1.441 [1.403-1.450] | 1.303 | 0.287 |
| bf16 | pack16 L14 rows512 | 1 | 512 | 0.022 [0.022-0.022] | 0.022 | 0.096 |
| bf16 | pack16 L2 rows512 | 1 | 512 | 0.022 [0.022-0.022] | 0.022 | 0.040 |
| bf16 | pack16 L8 rows512 | 1 | 512 | 0.022 [0.022-0.022] | 0.022 | 0.104 |
| bfp4_rows | engine_drain L14 | 2 | 0 | 0.026 [0.026-0.026] | 0.026 | 0.115 |
| bfp4_rows | engine_drain L2 | 2 | 0 | 0.026 [0.026-0.026] | 0.026 | 0.125 |
| bfp4_rows | engine_drain L8 | 2 | 0 | 0.026 [0.026-0.026] | 0.026 | 0.124 |
| bfp4_rows | engine_ready | 3 | 0 | 0.004 [0.004-0.004] | 0.004 | 0.258 |
| bfp4_rows | engine_region L0 | 2 | 0 | 0.001 [0.001-0.685] | 0.001 | 0.261 |
| bfp4_rows | engine_region L1 | 1 | 0 | 0.001 [0.001-0.001] | 0.001 | 0.085 |
| bfp4_rows | engine_region L10 | 1 | 0 | 0.013 [0.013-0.013] | 0.013 | 0.117 |
| bfp4_rows | engine_region L14 | 1 | 0 | 0.057 [0.056-0.057] | 0.054 | 0.130 |
| bfp4_rows | engine_region L2 | 3 | 0 | 0.039 [0.039-0.039] | 0.038 | 0.332 |
| bfp4_rows | engine_region L3 | 1 | 0 | 0.005 [0.005-0.005] | 0.005 | 0.091 |
| bfp4_rows | engine_region L4 | 1 | 0 | 0.005 [0.005-0.074] | 0.005 | 0.106 |
| bfp4_rows | engine_region L5 | 1 | 0 | 0.013 [0.013-0.013] | 0.013 | 0.158 |
| bfp4_rows | engine_region L6 | 1 | 0 | 0.013 [0.013-0.013] | 0.013 | 0.128 |
| bfp4_rows | engine_region L7 | 1 | 0 | 0.013 [0.013-0.092] | 0.013 | 0.278 |
| bfp4_rows | engine_region L8 | 3 | 0 | 0.130 [0.075-0.182] | 0.072 | 0.312 |
| bfp4_rows | engine_region L9 | 1 | 0 | 0.013 [0.005-0.013] | 0.013 | 0.149 |
| bfp4_rows | engine_signal | 17 | 0 | 0.086 [0.060-0.096] | 0.055 | 1.952 |
| bfp4_rows | record_copy L0 rows64000 | 3 | 192000 | 0.818 [0.815-0.821] | 0.803 | 0.562 |
| bfp4_rows | record_copy L14 rows512 | 1 | 512 | 0.004 [0.004-0.004] | 0.003 | 0.123 |
| bfp4_rows | record_copy L2 rows512 | 1 | 512 | 0.004 [0.004-0.004] | 0.003 | 0.123 |
| bfp4_rows | record_copy L8 rows512 | 1 | 512 | 0.004 [0.004-0.004] | 0.004 | 0.133 |

#### single_p1024000: the record copy, the 16-bit pack, the gather engine (per kind and layer)

| side | item | calls | rows a chip | dev ms slowest chip med [IQR] | dev ms median chip | host ms |
|---|---|---|---|---|---|---|
| bf16 | engine_derive | 1 | 0 | 0.004 [0.004-0.004] | 0.004 | 0.069 |
| bf16 | engine_drain L14 | 1 | 0 | 0.011 [0.011-0.011] | 0.011 | 0.058 |
| bf16 | engine_drain L2 | 1 | 0 | 0.832 [0.764-0.855] | 0.541 | 0.064 |
| bf16 | engine_drain L8 | 1 | 0 | 0.011 [0.011-0.011] | 0.011 | 0.062 |
| bf16 | engine_region L0 | 1 | 0 | 0.001 [0.001-0.001] | 0.001 | 0.111 |
| bf16 | engine_region L1 | 1 | 0 | 0.001 [0.001-0.001] | 0.001 | 0.109 |
| bf16 | engine_region L2 | 1 | 0 | 0.002 [0.002-0.002] | 0.002 | 0.093 |
| bf16 | engine_region L3 | 1 | 0 | 0.002 [0.002-0.002] | 0.002 | 0.091 |
| bf16 | engine_region L4 | 1 | 0 | 0.002 [0.002-0.002] | 0.002 | 0.088 |
| bf16 | engine_region L5 | 1 | 0 | 0.002 [0.002-0.002] | 0.002 | 0.095 |
| bf16 | engine_region L6 | 1 | 0 | 0.011 [0.002-0.011] | 0.011 | 0.134 |
| bf16 | engine_signal | 7 | 0 | 0.008 [0.008-0.008] | 0.008 | 0.468 |
| bf16 | pack16 L0 rows16000 | 3 | 48000 | 0.479 [0.470-0.486] | 0.451 | 0.492 |
| bf16 | pack16 L14 rows256 | 1 | 256 | 0.020 [0.020-0.020] | 0.020 | 0.029 |
| bf16 | pack16 L2 rows256 | 1 | 256 | 0.020 [0.020-0.020] | 0.020 | 0.029 |
| bf16 | pack16 L8 rows256 | 1 | 256 | 0.020 [0.020-0.020] | 0.020 | 0.029 |
| bfp4_rows | engine_derive | 1 | 0 | 0.004 [0.004-0.004] | 0.004 | 0.076 |
| bfp4_rows | engine_drain L14 | 1 | 0 | 0.011 [0.011-0.011] | 0.011 | 0.057 |
| bfp4_rows | engine_drain L2 | 1 | 0 | 0.771 [0.717-0.817] | 0.502 | 0.061 |
| bfp4_rows | engine_drain L8 | 1 | 0 | 0.011 [0.011-0.011] | 0.011 | 0.061 |
| bfp4_rows | engine_region L0 | 1 | 0 | 0.001 [0.001-0.001] | 0.001 | 0.121 |
| bfp4_rows | engine_region L1 | 1 | 0 | 0.001 [0.001-0.001] | 0.001 | 0.092 |
| bfp4_rows | engine_region L2 | 1 | 0 | 0.002 [0.002-0.002] | 0.002 | 0.087 |
| bfp4_rows | engine_region L3 | 1 | 0 | 0.002 [0.002-0.002] | 0.002 | 0.099 |
| bfp4_rows | engine_region L4 | 1 | 0 | 0.002 [0.002-0.002] | 0.002 | 0.093 |
| bfp4_rows | engine_region L5 | 1 | 0 | 0.002 [0.002-0.002] | 0.002 | 0.121 |
| bfp4_rows | engine_region L6 | 1 | 0 | 0.007 [0.002-0.011] | 0.002 | 0.131 |
| bfp4_rows | engine_signal | 7 | 0 | 0.050 [0.050-0.052] | 0.039 | 0.496 |
| bfp4_rows | record_copy L0 rows16000 | 3 | 48000 | 0.355 [0.347-0.382] | 0.328 | 0.527 |

#### 8x1k_p1024000: the record copy, the 16-bit pack, the gather engine (per kind and layer)

| side | item | calls | rows a chip | dev ms slowest chip med [IQR] | dev ms median chip | host ms |
|---|---|---|---|---|---|---|
| bf16 | engine_drain L14 | 2 | 0 | 0.026 [0.026-0.026] | 0.026 | 0.118 |
| bf16 | engine_drain L2 | 2 | 0 | 0.026 [0.026-0.026] | 0.026 | 0.548 |
| bf16 | engine_drain L8 | 2 | 0 | 0.026 [0.026-0.026] | 0.026 | 0.126 |
| bf16 | engine_ready | 3 | 0 | 0.004 [0.004-0.004] | 0.004 | 0.182 |
| bf16 | engine_region L0 | 2 | 0 | 0.001 [0.001-0.001] | 0.001 | 0.242 |
| bf16 | engine_region L1 | 1 | 0 | 0.001 [0.001-0.001] | 0.001 | 0.083 |
| bf16 | engine_region L14 | 1 | 0 | 0.057 [0.056-0.057] | 0.054 | 0.134 |
| bf16 | engine_region L2 | 3 | 0 | 0.006 [0.006-0.006] | 0.006 | 0.357 |
| bf16 | engine_region L3 | 1 | 0 | 0.005 [0.005-0.081] | 0.005 | 0.095 |
| bf16 | engine_region L4 | 1 | 0 | 0.013 [0.011-0.013] | 0.013 | 0.147 |
| bf16 | engine_region L5 | 1 | 0 | 0.013 [0.013-0.013] | 0.013 | 0.151 |
| bf16 | engine_region L6 | 1 | 0 | 0.130 [0.109-0.133] | 0.013 | 0.134 |
| bf16 | engine_region L7 | 1 | 0 | 0.032 [0.013-0.090] | 0.013 | 0.107 |
| bf16 | engine_region L8 | 2 | 0 | 0.070 [0.069-0.070] | 0.067 | 0.245 |
| bf16 | engine_signal | 14 | 0 | 0.054 [0.052-0.055] | 0.032 | 1.278 |
| bf16 | pack16 L0 rows128000 | 3 | 384000 | 2.638 [2.634-2.646] | 2.513 | 0.276 |
| bf16 | pack16 L14 rows1024 | 1 | 1024 | 0.026 [0.026-0.026] | 0.025 | 0.072 |
| bf16 | pack16 L2 rows1024 | 1 | 1024 | 0.026 [0.026-0.026] | 0.025 | 0.043 |
| bf16 | pack16 L8 rows1024 | 1 | 1024 | 0.026 [0.026-0.026] | 0.025 | 0.069 |
| bfp4_rows | engine_drain L14 | 2 | 0 | 0.026 [0.026-0.026] | 0.026 | 0.116 |
| bfp4_rows | engine_drain L2 | 2 | 0 | 0.026 [0.026-0.026] | 0.026 | 0.125 |
| bfp4_rows | engine_drain L8 | 2 | 0 | 0.026 [0.026-0.026] | 0.026 | 0.125 |
| bfp4_rows | engine_ready | 3 | 0 | 0.004 [0.004-0.004] | 0.004 | 0.215 |
| bfp4_rows | engine_region L0 | 2 | 0 | 0.001 [0.001-0.001] | 0.001 | 0.246 |
| bfp4_rows | engine_region L1 | 1 | 0 | 0.001 [0.001-0.001] | 0.001 | 0.085 |
| bfp4_rows | engine_region L14 | 1 | 0 | 0.057 [0.056-0.057] | 0.054 | 0.140 |
| bfp4_rows | engine_region L2 | 3 | 0 | 0.019 [0.018-0.019] | 0.018 | 0.311 |
| bfp4_rows | engine_region L3 | 1 | 0 | 0.005 [0.005-0.013] | 0.005 | 0.085 |
| bfp4_rows | engine_region L4 | 1 | 0 | 0.013 [0.011-0.013] | 0.013 | 0.281 |
| bfp4_rows | engine_region L5 | 1 | 0 | 0.013 [0.013-0.144] | 0.013 | 0.152 |
| bfp4_rows | engine_region L6 | 1 | 0 | 0.129 [0.090-0.130] | 0.013 | 0.131 |
| bfp4_rows | engine_region L7 | 1 | 0 | 0.013 [0.013-0.061] | 0.013 | 0.097 |
| bfp4_rows | engine_region L8 | 2 | 0 | 0.069 [0.069-0.070] | 0.067 | 0.232 |
| bfp4_rows | engine_signal | 14 | 0 | 0.060 [0.055-0.075] | 0.046 | 1.081 |
| bfp4_rows | record_copy L0 rows128000 | 3 | 384000 | 1.638 [1.635-1.641] | 1.611 | 0.529 |
| bfp4_rows | record_copy L14 rows1024 | 1 | 1024 | 0.007 [0.007-0.007] | 0.006 | 0.124 |
| bfp4_rows | record_copy L2 rows1024 | 1 | 1024 | 0.007 [0.007-0.007] | 0.006 | 0.172 |
| bfp4_rows | record_copy L8 rows1024 | 1 | 1024 | 0.007 [0.007-0.007] | 0.006 | 0.136 |

#### 4x2k_p131072: the record copy, the 16-bit pack, the gather engine (per kind and layer)

| side | item | calls | rows a chip | dev ms slowest chip med [IQR] | dev ms median chip | host ms |
|---|---|---|---|---|---|---|
| bf16 | pack16 L1 rows8192 | 1 | 8192 | 0.077 [0.077-0.077] | 0.076 | 0.104 |
| bf16 | pack16 L10 rows8192 | 1 | 8192 | 0.077 [0.077-0.077] | 0.076 | 0.037 |
| bf16 | pack16 L14 rows512 | 1 | 512 | 0.022 [0.022-0.022] | 0.022 | 0.104 |
| bf16 | pack16 L2 rows512 | 1 | 512 | 0.022 [0.022-0.022] | 0.022 | 0.101 |
| bf16 | pack16 L8 rows512 | 1 | 512 | 0.022 [0.022-0.022] | 0.022 | 0.100 |
| bfp4_rows | record_copy L1 rows8192 | 1 | 8192 | 0.033 [0.033-0.033] | 0.032 | 0.133 |
| bfp4_rows | record_copy L10 rows8192 | 1 | 8192 | 0.033 [0.033-0.033] | 0.032 | 0.191 |
| bfp4_rows | record_copy L14 rows512 | 1 | 512 | 0.004 [0.004-0.004] | 0.003 | 0.122 |
| bfp4_rows | record_copy L2 rows512 | 1 | 512 | 0.004 [0.004-0.004] | 0.004 | 0.139 |
| bfp4_rows | record_copy L8 rows512 | 1 | 512 | 0.004 [0.004-0.004] | 0.004 | 0.158 |

#### single_p131072: the record copy, the 16-bit pack, the gather engine (per kind and layer)

| side | item | calls | rows a chip | dev ms slowest chip med [IQR] | dev ms median chip | host ms |
|---|---|---|---|---|---|---|
| bf16 | pack16 L0 rows2048 | 3 | 6144 | 0.076 [0.076-0.076] | 0.074 | 0.082 |
| bf16 | pack16 L14 rows256 | 1 | 256 | 0.020 [0.020-0.020] | 0.020 | 0.029 |
| bf16 | pack16 L2 rows256 | 1 | 256 | 0.020 [0.020-0.020] | 0.020 | 0.028 |
| bf16 | pack16 L8 rows256 | 1 | 256 | 0.020 [0.020-0.020] | 0.020 | 0.031 |


## 4. The engine's timeline: hidden and exposed transfer, both formats (device-clock stamps)

How to read the stamps tables:
- "Engine past compute" is end_gather - end_compute of each region: the time the engine kept walking after the
  region's compute ended. It is exposed.
- "Drains" is the span of each deadline drain on the compute queue. It is exposed.
- Everything else the engine sends runs beside a region's compute, hidden.
- "Record copy" / "16-bit pack" is the stamped span on the compute queue, from the stamp before the launch to the stamp
  after. It includes any time the device waited for the host to launch it.
- Each value is for the chip with the most exposure, median over runs.

#### Pass A: stamps only, no profiler (`/scratch/dnijemcevic/sr2/stamps_noprof`, 12 rounds a side)

### 4x2k_p1024000: device-clock stamps (ms a chunk; the chip with the most engine exposure, median over runs)

| side | runs | region compute spans | engine past compute (exposed in regions) | drains (exposed) | engine exposed total | record copy | 16-bit pack |
|---|---|---|---|---|---|---|---|
| bf16 | 12 | 28.780 [27.631, 29.714] IQR 28.435-29.228 | 0.408 [0.387, 0.440] IQR 0.397-0.418 | 0.084 [0.084, 0.133] IQR 0.084-0.084 | 0.492 [0.470, 0.573] IQR 0.480-0.502 | 0.000 [0.000, 0.000] IQR 0.000-0.000 | 1.458 [1.421, 1.530] IQR 1.452-1.491 |
| bfp4_rows | 12 | 29.490 [28.979, 30.102] IQR 29.310-29.604 | 0.406 [0.378, 0.419] IQR 0.403-0.414 | 0.084 [0.083, 0.084] IQR 0.084-0.084 | 0.489 [0.462, 0.503] IQR 0.487-0.498 | 1.324 [1.176, 1.442] IQR 1.278-1.373 | 0.000 [0.000, 0.000] IQR 0.000-0.000 |

bf16: each deadline drain, slowest chip, median [min, max] over runs: #0 source 2 k: 0.014 [0.014, 0.064]; #1 source 2 h: 0.014 [0.014, 0.015]; #2 source 8 k: 0.014 [0.014, 0.014]; #3 source 8 h: 0.014 [0.014, 0.015]; #4 source 14 k: 0.014 [0.014, 0.014]; #5 source 14 h: 0.014 [0.014, 0.015]

bfp4_rows: each deadline drain, slowest chip, median [min, max] over runs: #0 source 2 k: 0.014 [0.014, 0.015]; #1 source 2 h: 0.014 [0.014, 0.014]; #2 source 8 k: 0.014 [0.014, 0.015]; #3 source 8 h: 0.014 [0.014, 0.015]; #4 source 14 k: 0.014 [0.014, 0.014]; #5 source 14 h: 0.014 [0.014, 0.015]

### 8x1k_p1024000: device-clock stamps (ms a chunk; the chip with the most engine exposure, median over runs)

| side | runs | region compute spans | engine past compute (exposed in regions) | drains (exposed) | engine exposed total | record copy | 16-bit pack |
|---|---|---|---|---|---|---|---|
| bf16 | 12 | 28.101 [26.860, 29.466] IQR 27.226-28.749 | 0.348 [0.279, 0.593] IQR 0.294-0.410 | 0.084 [0.084, 0.115] IQR 0.084-0.084 | 0.446 [0.363, 0.677] IQR 0.379-0.517 | 0.000 [0.000, 0.000] IQR 0.000-0.000 | 2.640 [2.521, 2.811] IQR 2.599-2.705 |
| bfp4_rows | 12 | 27.902 [26.844, 31.678] IQR 27.522-29.372 | 0.354 [0.273, 2.238] IQR 0.308-0.411 | 0.084 [0.084, 0.365] IQR 0.084-0.084 | 0.438 [0.358, 2.322] IQR 0.391-0.537 | 2.361 [1.893, 3.349] IQR 2.021-3.060 | 0.000 [0.000, 0.000] IQR 0.000-0.000 |

bf16: each deadline drain, slowest chip, median [min, max] over runs: #0 source 2 k: 0.014 [0.014, 0.047]; #1 source 2 h: 0.014 [0.014, 0.015]; #2 source 8 k: 0.014 [0.014, 0.014]; #3 source 8 h: 0.014 [0.014, 0.015]; #4 source 14 k: 0.014 [0.014, 0.014]; #5 source 14 h: 0.014 [0.014, 0.015]

bfp4_rows: each deadline drain, slowest chip, median [min, max] over runs: #0 source 2 k: 0.014 [0.014, 0.168]; #1 source 2 h: 0.014 [0.014, 0.015]; #2 source 8 k: 0.014 [0.014, 0.157]; #3 source 8 h: 0.014 [0.014, 0.016]; #4 source 14 k: 0.014 [0.014, 0.062]; #5 source 14 h: 0.014 [0.014, 0.015]

### single_p1024000: device-clock stamps (ms a chunk; the chip with the most engine exposure, median over runs)

| side | runs | region compute spans | engine past compute (exposed in regions) | drains (exposed) | engine exposed total | record copy | 16-bit pack |
|---|---|---|---|---|---|---|---|
| bf16 | 12 | 7.126 [7.031, 7.876] IQR 7.085-7.166 | 0.750 [0.609, 0.878] IQR 0.679-0.816 | 0.743 [0.489, 0.868] IQR 0.604-0.825 | 1.464 [1.319, 1.591] IQR 1.360-1.530 | 0.000 [0.000, 0.000] IQR 0.000-0.000 | 0.535 [0.508, 1.251] IQR 0.515-0.660 |
| bfp4_rows | 12 | 7.212 [7.022, 7.633] IQR 7.114-7.319 | 0.665 [0.505, 0.807] IQR 0.581-0.738 | 0.848 [0.762, 1.047] IQR 0.816-0.897 | 1.526 [1.346, 1.738] IQR 1.474-1.575 | 0.423 [0.227, 1.090] IQR 0.319-0.594 | 0.000 [0.000, 0.000] IQR 0.000-0.000 |

bf16: each deadline drain, slowest chip, median [min, max] over runs: #0 source 2 : 0.863 [0.611, 0.934]; #1 source 8 : 0.012 [0.012, 0.013]; #2 source 14 : 0.012 [0.012, 0.012]

bfp4_rows: each deadline drain, slowest chip, median [min, max] over runs: #0 source 2 : 0.934 [0.795, 1.024]; #1 source 8 : 0.012 [0.012, 0.012]; #2 source 14 : 0.012 [0.012, 0.012]


#### Pass B: stamps inside profiled runs (`/scratch/dnijemcevic/sr2/stamps`, 10 rounds a side)

### 4x2k_p1024000: device-clock stamps (ms a chunk; the chip with the most engine exposure, median over runs)

| side | runs | region compute spans | engine past compute (exposed in regions) | drains (exposed) | engine exposed total | record copy | 16-bit pack |
|---|---|---|---|---|---|---|---|
| bf16 | 10 | 36.006 [33.486, 41.102] IQR 34.533-37.565 | 1.631 [1.256, 2.716] IQR 1.570-1.830 | 0.571 [0.526, 1.074] IQR 0.563-0.621 | 2.254 [1.828, 3.285] IQR 2.176-2.539 | 0.000 [0.000, 0.000] IQR 0.000-0.000 | 1.958 [1.821, 6.414] IQR 1.881-2.073 |
| bfp4_rows | 10 | 40.484 [36.648, 47.218] IQR 37.586-41.837 | 1.585 [1.024, 6.703] IQR 1.448-1.975 | 0.538 [0.471, 0.625] IQR 0.525-0.558 | 2.122 [1.585, 7.227] IQR 2.016-2.518 | 2.355 [2.285, 2.887] IQR 2.311-2.414 | 0.000 [0.000, 0.000] IQR 0.000-0.000 |

bf16: each deadline drain, slowest chip, median [min, max] over runs: #0 source 2 k: 0.118 [0.110, 0.145]; #1 source 2 h: 0.014 [0.014, 0.582]; #2 source 8 k: 0.186 [0.129, 0.209]; #3 source 8 h: 0.014 [0.014, 0.014]; #4 source 14 k: 0.245 [0.181, 0.284]; #5 source 14 h: 0.014 [0.014, 0.014]

bfp4_rows: each deadline drain, slowest chip, median [min, max] over runs: #0 source 2 k: 0.118 [0.111, 0.194]; #1 source 2 h: 0.014 [0.014, 0.015]; #2 source 8 k: 0.186 [0.126, 0.211]; #3 source 8 h: 0.014 [0.014, 0.014]; #4 source 14 k: 0.195 [0.125, 0.211]; #5 source 14 h: 0.014 [0.014, 0.015]

### 8x1k_p1024000: device-clock stamps (ms a chunk; the chip with the most engine exposure, median over runs)

| side | runs | region compute spans | engine past compute (exposed in regions) | drains (exposed) | engine exposed total | record copy | 16-bit pack |
|---|---|---|---|---|---|---|---|
| bf16 | 10 | 33.970 [32.050, 36.176] IQR 33.325-35.485 | 1.110 [0.978, 2.554] IQR 1.063-2.005 | 0.380 [0.367, 0.525] IQR 0.376-0.420 | 1.533 [1.410, 2.928] IQR 1.469-2.408 | 0.000 [0.000, 0.000] IQR 0.000-0.000 | 3.250 [2.929, 4.268] IQR 3.110-3.369 |
| bfp4_rows | 10 | 32.732 [31.570, 37.273] IQR 32.556-33.121 | 1.114 [0.604, 2.126] IQR 0.863-1.291 | 0.442 [0.302, 1.374] IQR 0.392-0.476 | 1.677 [1.083, 2.554] IQR 1.360-1.738 | 3.211 [2.941, 3.702] IQR 3.000-3.588 | 0.000 [0.000, 0.000] IQR 0.000-0.000 |

bf16: each deadline drain, slowest chip, median [min, max] over runs: #0 source 2 k: 0.014 [0.014, 0.014]; #1 source 2 h: 0.014 [0.014, 0.015]; #2 source 8 k: 0.192 [0.123, 0.282]; #3 source 8 h: 0.014 [0.014, 0.014]; #4 source 14 k: 0.188 [0.122, 0.219]; #5 source 14 h: 0.014 [0.014, 0.014]

bfp4_rows: each deadline drain, slowest chip, median [min, max] over runs: #0 source 2 k: 0.014 [0.014, 0.014]; #1 source 2 h: 0.015 [0.014, 1.027]; #2 source 8 k: 0.131 [0.125, 0.198]; #3 source 8 h: 0.014 [0.014, 0.014]; #4 source 14 k: 0.185 [0.121, 0.260]; #5 source 14 h: 0.014 [0.014, 0.014]

### single_p1024000: device-clock stamps (ms a chunk; the chip with the most engine exposure, median over runs)

| side | runs | region compute spans | engine past compute (exposed in regions) | drains (exposed) | engine exposed total | record copy | 16-bit pack |
|---|---|---|---|---|---|---|---|
| bf16 | 10 | 8.128 [7.492, 9.107] IQR 7.789-8.867 | 0.752 [0.580, 5.518] IQR 0.632-1.186 | 0.755 [0.502, 0.945] IQR 0.680-0.870 | 1.449 [1.333, 6.378] IQR 1.439-1.757 | 0.000 [0.000, 0.000] IQR 0.000-0.000 | 0.516 [0.510, 70.457] IQR 0.512-0.522 |
| bfp4_rows | 10 | 8.169 [7.736, 9.684] IQR 7.913-8.267 | 0.823 [0.632, 4.205] IQR 0.767-0.986 | 0.661 [0.339, 0.882] IQR 0.590-0.748 | 1.526 [1.300, 4.959] IQR 1.460-1.639 | 0.516 [0.227, 0.870] IQR 0.480-0.689 | 0.000 [0.000, 0.000] IQR 0.000-0.000 |

bf16: each deadline drain, slowest chip, median [min, max] over runs: #0 source 2 : 0.844 [0.568, 0.974]; #1 source 8 : 0.012 [0.012, 0.236]; #2 source 14 : 0.012 [0.012, 0.012]

bfp4_rows: each deadline drain, slowest chip, median [min, max] over runs: #0 source 2 : 0.726 [0.587, 0.883]; #1 source 8 : 0.012 [0.012, 0.012]; #2 source 14 : 0.012 [0.012, 0.012]


What the stamps show:

- **4x2k@1M, pass A.** Nothing of the history transfer is exposed at a deadline: all 6 drains are 0.014 ms in both
  formats. The engine overruns its regions by 0.408 (16-bit) against 0.406 ms (4-bit). Total exposure is 0.492
  against 0.489.
  - The copy's three spans are 0.600 / 0.330 / 0.311 ms, against the pack's 0.533 / 0.490 / 0.429 (timeline below).
  - The first copy's 0.600 is above its 0.27 ms of program time: the device waited for the copy's launch. It is the
    first 4-bit-only launch of the chunk, and its host time is 0.19 ms a call against the pack's 0.10.
  - The two copies inside region ('attn', 0) end 0.21 ms earlier than the 16-bit packs in the median-wall runs (6.195 against 6.409 ms from
    layer 0). The engine can only walk sources 8 / 14 once their copy is done.
- **8x1k@1M, pass A.** Exposure 0.446 against 0.438.
- **single@1M, pass A.** Exposure 1.464 [IQR 1.360-1.530] against 1.526 [1.474-1.575].
  - The first drain (source 2) is 0.863 against 0.934 ms here. In pass B it is 0.844 against 0.726, so the sign flips
    between passes: noise.
  - The single engine has only the idle region and layer 0-1 attention regions before source 2's deadline at layer
    2, and the drain sends the rest in both formats.
- **Pass B against pass A.** With the profiler on, exposure reads 4.6x higher at 4x2k@1M: 2.254 against 0.492. In
  profiled runs the host paces the device (per-call bookkeeping), regions stretch, and stamps include host waits. So
  pass B's engine numbers are not chunk truth. Its 16-bit / 4-bit comparison is still at parity: 2.254 against 2.122.

Timelines (pass A; the median-wall run of each side; the chip with the most exposure; ms from its first stamp. The
sparse_sdpa of layers without a history source is left out):

4x2k_p1024000 bf16, run s07 (device - ms, wall 102.92 ms), chip 8:

| ms start | ms end | dur | event |
|---|---|---|---|
| 0.000 |  |  | L00 layer_start |
| 2.495 | 3.028 | 0.533 | L00 pack16 rows64000 |
| 3.033 | 5.488 | 2.455 | region ('attn', 0) compute |
| 3.411 | 3.653 | 0.242 | L00 sparse_sdpa |
| 5.489 | 5.979 | 0.490 | L00 pack16 rows64000 |
| 5.980 | 6.409 | 0.429 | L00 pack16 rows64000 |
| 6.410 | 6.452 | 0.042 | region ('attn', 0) engine past compute |
| 8.226 |  |  | L01 layer_start |
| 8.231 | 11.703 | 3.472 | region ('dec',) compute |
| 11.703 | 11.717 | 0.013 | region ('dec',) engine past compute |
| 13.277 | 13.497 | 0.220 | L01 sparse_sdpa |
| 16.067 |  |  | L02 layer_start |
| 16.677 | 16.700 | 0.023 | L02 pack16 rows512 |
| 16.705 | 16.942 | 0.237 | region ('tails', 2) compute |
| 16.942 | 16.979 | 0.037 | region ('tails', 2) engine past compute |
| 17.011 | 17.024 | 0.014 | drain source 2 k |
| 17.073 | 22.884 | 5.811 | region (('score', 2), ('topk', 2)) compute |
| 22.884 | 22.925 | 0.041 | region (('score', 2), ('topk', 2)) engine past compute |
| 23.412 | 23.426 | 0.014 | drain source 2 h |
| 23.584 | 24.814 | 1.230 | region ('attn', 2) compute |
| 23.981 | 24.436 | 0.454 | L02 sparse_sdpa |
| 24.814 | 24.841 | 0.027 | region ('attn', 2) engine past compute |
| 26.708 |  |  | L03 layer_start |
| 43.940 |  |  | L08 layer_start |
| 44.478 | 44.501 | 0.023 | L08 pack16 rows512 |
| 44.506 | 44.714 | 0.208 | region ('tails', 8) compute |
| 44.714 | 44.738 | 0.024 | region ('tails', 8) engine past compute |
| 44.769 | 44.783 | 0.014 | drain source 8 k |
| 44.830 | 49.983 | 5.153 | region (('score', 8), ('topk', 8)) compute |
| 49.983 | 49.984 | 0.001 | region (('score', 8), ('topk', 8)) engine past compute |
| 50.115 | 50.129 | 0.014 | drain source 8 h |
| 50.593 | 51.024 | 0.431 | L08 sparse_sdpa |
| 53.659 |  |  | L09 layer_start |
| 69.811 |  |  | L14 layer_start |
| 71.442 | 71.465 | 0.023 | L14 pack16 rows512 |
| 71.470 | 71.676 | 0.206 | region ('tails', 14) compute |
| 71.676 | 71.677 | 0.001 | region ('tails', 14) engine past compute |
| 71.710 | 71.724 | 0.014 | drain source 14 k |
| 77.199 | 77.213 | 0.014 | drain source 14 h |
| 77.662 | 78.098 | 0.437 | L14 sparse_sdpa |

4x2k_p1024000 bfp4_rows, run s10 (device - ms, wall 102.35 ms), chip 5:

| ms start | ms end | dur | event |
|---|---|---|---|
| 0.000 |  |  | L00 layer_start |
| 2.293 | 2.893 | 0.600 | L00 record_copy rows64000 |
| 2.899 | 5.552 | 2.654 | region ('attn', 0) compute |
| 4.838 | 5.159 | 0.321 | L00 sparse_sdpa |
| 5.553 | 5.883 | 0.330 | L00 record_copy rows64000 |
| 5.884 | 6.195 | 0.311 | L00 record_copy rows64000 |
| 6.196 | 6.232 | 0.037 | region ('attn', 0) engine past compute |
| 8.035 |  |  | L01 layer_start |
| 8.040 | 11.537 | 3.497 | region ('dec',) compute |
| 11.537 | 11.574 | 0.037 | region ('dec',) engine past compute |
| 13.103 | 13.318 | 0.215 | L01 sparse_sdpa |
| 15.826 |  |  | L02 layer_start |
| 16.314 | 16.318 | 0.004 | L02 record_copy rows512 |
| 16.324 | 16.559 | 0.236 | region ('tails', 2) compute |
| 16.559 | 16.572 | 0.013 | region ('tails', 2) engine past compute |
| 16.604 | 16.617 | 0.014 | drain source 2 k |
| 16.677 | 22.626 | 5.949 | region (('score', 2), ('topk', 2)) compute |
| 22.626 | 22.656 | 0.031 | region (('score', 2), ('topk', 2)) engine past compute |
| 22.865 | 22.879 | 0.014 | drain source 2 h |
| 23.034 | 24.222 | 1.188 | region ('attn', 2) compute |
| 23.395 | 23.843 | 0.448 | L02 sparse_sdpa |
| 24.222 | 24.258 | 0.036 | region ('attn', 2) engine past compute |
| 26.571 |  |  | L03 layer_start |
| 43.616 |  |  | L08 layer_start |
| 44.071 | 44.076 | 0.005 | L08 record_copy rows512 |
| 44.082 | 44.288 | 0.207 | region ('tails', 8) compute |
| 44.288 | 44.315 | 0.026 | region ('tails', 8) engine past compute |
| 44.346 | 44.360 | 0.014 | drain source 8 k |
| 44.413 | 49.720 | 5.306 | region (('score', 8), ('topk', 8)) compute |
| 49.720 | 49.721 | 0.001 | region (('score', 8), ('topk', 8)) engine past compute |
| 49.784 | 49.798 | 0.014 | drain source 8 h |
| 50.257 | 50.686 | 0.429 | L08 sparse_sdpa |
| 53.294 |  |  | L09 layer_start |
| 69.013 |  |  | L14 layer_start |
| 70.425 | 70.429 | 0.004 | L14 record_copy rows512 |
| 70.434 | 70.635 | 0.201 | region ('tails', 14) compute |
| 70.635 | 70.637 | 0.001 | region ('tails', 14) engine past compute |
| 70.668 | 70.682 | 0.014 | drain source 14 k |
| 75.779 | 75.793 | 0.014 | drain source 14 h |
| 76.232 | 76.660 | 0.428 | L14 sparse_sdpa |

single_p1024000 bf16, run s04 (device - ms, wall 97.05 ms), chip 15:

| ms start | ms end | dur | event |
|---|---|---|---|
| 0.000 |  |  | L00 layer_start |
| 1.594 | 1.795 | 0.202 | L00 sparse_sdpa |
| 4.260 |  |  | L01 layer_start |
| 4.464 | 4.715 | 0.251 | L01 pack16 rows16000 |
| 5.579 | 5.586 | 0.006 | region idle compute |
| 5.587 | 5.753 | 0.166 | L01 pack16 rows16000 |
| 5.754 | 5.911 | 0.156 | L01 pack16 rows16000 |
| 5.912 | 6.088 | 0.176 | region idle engine past compute |
| 7.680 | 7.940 | 0.260 | L01 sparse_sdpa |
| 10.737 |  |  | L02 layer_start |
| 16.733 | 17.520 | 0.787 | drain source 2 |
| 17.520 | 17.541 | 0.021 | L02 pack16 rows256 |
| 18.157 | 18.609 | 0.452 | L02 sparse_sdpa |
| 21.050 |  |  | L03 layer_start |
| 38.612 |  |  | L08 layer_start |
| 44.664 | 44.675 | 0.012 | drain source 8 |
| 44.676 | 44.697 | 0.021 | L08 pack16 rows256 |
| 45.523 | 45.959 | 0.436 | L08 sparse_sdpa |
| 48.440 |  |  | L09 layer_start |
| 64.814 |  |  | L14 layer_start |
| 71.904 | 71.916 | 0.012 | drain source 14 |
| 71.917 | 71.938 | 0.021 | L14 pack16 rows256 |
| 72.731 | 73.169 | 0.438 | L14 sparse_sdpa |

single_p1024000 bfp4_rows, run s06 (device - ms, wall 96.94 ms), chip 25:

| ms start | ms end | dur | event |
|---|---|---|---|
| 0.000 |  |  | L00 layer_start |
| 1.662 | 1.863 | 0.201 | L00 sparse_sdpa |
| 4.010 |  |  | L01 layer_start |
| 4.015 | 4.245 | 0.230 | L01 record_copy rows16000 |
| 5.366 | 5.372 | 0.006 | region idle compute |
| 5.373 | 5.455 | 0.082 | L01 record_copy rows16000 |
| 5.474 | 5.892 | 0.418 | L01 record_copy rows16000 |
| 5.917 | 6.056 | 0.139 | region idle engine past compute |
| 7.920 | 8.171 | 0.251 | L01 sparse_sdpa |
| 10.996 |  |  | L02 layer_start |
| 16.846 | 17.709 | 0.863 | drain source 2 |
| 18.383 | 18.847 | 0.463 | L02 sparse_sdpa |
| 21.351 |  |  | L03 layer_start |
| 38.754 |  |  | L08 layer_start |
| 44.444 | 44.456 | 0.012 | drain source 8 |
| 45.369 | 45.802 | 0.434 | L08 sparse_sdpa |
| 48.140 |  |  | L09 layer_start |
| 64.051 |  |  | L14 layer_start |
| 70.663 | 70.675 | 0.012 | drain source 14 |
| 71.437 | 71.867 | 0.430 | L14 sparse_sdpa |


## 5. Ledger a chunk: 16-bit total -> each op's difference -> 4-bit total

Means over the 12 profiled runs. Each run is counted on its own slowest chip; programs that no call launched are
included. The per-op means then add exactly to the side's mean total (sum check). The last line compares that to the
clean walls' difference of means. Its remainder is host / idle time, which the wall has and the device total does not.

Ops that the format does not touch appear here because of run-to-run variance. Examples: the MoE's moe_head
(-0.19 at 4x2k@1M) and mhc_post. Their medians are equal within the spread (section 3 lists none of them beyond it
except moe_head at 4x2k@1M, -0.21, which the 4-bit change cannot reach).


#### 4x2k_p1024000

Ledger (additive, mean over runs on each run's slowest chip; ms a chunk):

| item | ms |
|---|---|
| bf16 device total (mean) | 92.306 |
| attention | 16-BIT PACK (bringup.ds41.ckv_bfp4_rows_targets) | -1.340 |
| attention | RECORD COPY (chunk_program PAGE_MULTI, dm grid) | +0.806 |
| indexer | bringup.ds41.ring_indexer_score 32x256x128 bfp4 · 524288x128 bfp8 | +0.210 |
| experts | bringup.ds41.moe_block.moe_head 1024x1280 bf16 · 2657280x32 bf16 | -0.191 |
| compressor | bringup.ds41.high_bw_all_gather 512x512 bf16 · 4096x512 bf16 | -0.160 |
| indexer | bringup.ds41.rms_norm 256x1792 bf16 · 256x512 bf16 | +0.144 |
| attn_residual | bringup.ds41.mhc_post 256x5120 bf16 · 256x20480 bf16 | -0.140 |
| attention | linear 256x8192 bfp8 · 8192x5120 bfp8 | +0.119 |
| compressor | untilize_with_unpadding 4096x512 bf16 | -0.095 |
| compressor | bringup.ds41.high_bw_all_gather 1024x512 bf16 · 8192x512 bf16 | -0.094 |
| attention | bringup.ds41.sparse_sdpa 64x256x512 bf16 · 532480x320 u8 | +0.093 |
| compressor | bringup.ds41.high_bw_all_gather 512x320 u8 · 4096x320 u8 | +0.084 |
| attention | bringup.ds41.grouped_matmul 256x1280 bfp8 · 163840x256 bfp8 | -0.080 |
| compressor | reshape 4096x512 bf16 | -0.077 |
| compressor | multiply 4096x512 bf16 · 4096x1 bf16 | -0.073 |
| every other op (129 rows) | -0.351 |
| = bfp4_rows device total (mean) | 91.161 (sum check: 91.161) |
| wall difference of means (clean) | +5.474 (device -1.145; remainder host / idle +6.619) |

#### single_p1024000

Ledger (additive, mean over runs on each run's slowest chip; ms a chunk):

| item | ms |
|---|---|
| bf16 device total (mean) | 89.171 |
| engram_rows | 16-BIT PACK (bringup.ds41.ckv_bfp4_rows) | -0.454 |
| experts | to_layout 256x5120 bf16 | -0.426 |
| experts | bringup.ds41.moe_block.routed_experts_combine 8192x5120 bf16 · 1x384 u32 | +0.340 |
| engram_rows | RECORD COPY (chunk_program PAGE_MULTI, dm grid) | +0.320 |
| compressor | bringup.ds41.high_bw_all_gather 512x512 bf16 · 4096x512 bf16 | -0.200 |
| attention | bringup.ds41.layer_send 384x512 bf16 · 128x512 bf16 | -0.170 |
| attn_residual | bringup.ds41.mhc_post 256x5120 bf16 · 256x20480 bf16 | +0.167 |
| indexer | bringup.ds41.ring_indexer_score 32x256x128 bfp4 · 524288x128 bfp8 | +0.150 |
| attention | bringup.ds41.rotary_embedding_indexed 64x256x512 bf16 · 256x64 bf16 | -0.141 |
| ffn_residual | bringup.ds41.layer_send 192x512 bf16 · 192x512 bf16 | -0.131 |
| attention | bringup.ds41.sparse_sdpa 64x256x512 bf16 · 532480x320 u8 | +0.126 |
| experts | bringup.ds41.moe_block.sparse_dispatch_2d 8192x5120 bf16 · 1x512 u32 | +0.101 |
| compressor | untilize_with_unpadding 4096x512 bf16 | -0.099 |
| compressor | bringup.ds41.high_bw_all_gather 1024x512 bf16 · 8192x512 bf16 | -0.095 |
| history_gather | gather_engine drain | -0.087 |
| every other op (108 rows) | -0.143 |
| = bfp4_rows device total (mean) | 88.429 (sum check: 88.429) |
| wall difference of means (clean) | -0.672 (device -0.741; remainder host / idle +0.069) |

#### 8x1k_p1024000

Ledger (additive, mean over runs on each run's slowest chip; ms a chunk):

| item | ms |
|---|---|
| bf16 device total (mean) | 98.862 |
| attention | 16-BIT PACK (bringup.ds41.ckv_bfp4_rows_targets) | -2.465 |
| attention | RECORD COPY (chunk_program PAGE_MULTI, dm grid) | +1.609 |
| attn_residual | bringup.ds41.mhc_post 256x5120 bf16 · 256x20480 bf16 | -0.295 |
| indexer | linear 256x1280 bfp8 · 1280x4096 bfp8 | +0.173 |
| compressor | bringup.ds41.high_bw_all_gather 512x512 bf16 · 4096x512 bf16 | -0.163 |
| experts | bringup.ds41.moe_block.moe_head 1024x1280 bf16 · 2657280x32 bf16 | +0.156 |
| indexer | bringup.ds41.rotary_embedding_indexed 256x4096 bf16 · 256x64 bf16 | +0.126 |
| compressor | bringup.ds41.embedding 1x8192 u32 · 8192x256 bf16 | -0.108 |
| compressor | bringup.ds41.high_bw_all_gather 1024x512 bf16 · 8192x512 bf16 | -0.096 |
| compressor | untilize_with_unpadding 4096x512 bf16 | -0.095 |
| history_gather | gather_engine region | -0.089 |
| experts | bringup.ds41.moe_block.routed_experts_combine 8192x5120 bf16 · 1x384 u32 | -0.085 |
| compressor | bringup.ds41.high_bw_all_gather 512x320 u8 · 4096x320 u8 | +0.081 |
| compressor | 16-BIT PACK (bringup.ds41.ckv_bfp4_rows_targets) | -0.076 |
| compressor | reshape 4096x512 bf16 | -0.076 |
| every other op (126 rows) | +0.075 |
| = bfp4_rows device total (mean) | 97.534 (sum check: 97.534) |
| wall difference of means (clean) | -1.507 (device -1.328; remainder host / idle -0.179) |

#### 4x2k_p131072

Ledger (additive, mean over runs on each run's slowest chip; ms a chunk):

| item | ms |
|---|---|
| bf16 device total (mean) | 77.775 |
| compressor | bringup.ds41.high_bw_all_gather 512x512 bf16 · 4096x512 bf16 | -0.163 |
| attention | 16-BIT PACK (bringup.ds41.ckv_bfp4_rows_targets) | -0.151 |
| ffn_residual | bringup.ds41.layer_send 192x512 bf16 · 192x512 bf16 | +0.103 |
| history_gather | bringup.ds41.chunk_program 532480x320 u8 · 16384x320 u8 | +0.098 |
| compressor | bringup.ds41.high_bw_all_gather 1024x512 bf16 · 8192x512 bf16 | -0.096 |
| experts | bringup.ds41.moe_block.moe_head 1024x1280 bf16 · 2657280x32 bf16 | -0.095 |
| compressor | untilize_with_unpadding 4096x512 bf16 | -0.095 |
| attn_residual | bringup.ds41.mhc_post 256x5120 bf16 · 256x20480 bf16 | +0.086 |
| compressor | bringup.ds41.high_bw_all_gather 512x320 u8 · 4096x320 u8 | +0.081 |
| compressor | reshape 4096x512 bf16 | -0.077 |
| compressor | multiply 4096x512 bf16 · 4096x1 bf16 | -0.073 |
| compressor | bringup.ds41.ckv_bfp4 512x512 bf16 · 512x320 u8 | +0.072 |
| indexer_keys | bringup.ds41.chunk_program 524288x128 bfp8 · 65536x128 bfp8 | -0.071 |
| compressor | 16-BIT PACK (bringup.ds41.ckv_bfp4_rows_targets) | -0.066 |
| attention | RECORD COPY (chunk_program PAGE_MULTI, dm grid) | +0.064 |
| every other op (126 rows) | -0.121 |
| = bfp4_rows device total (mean) | 77.274 (sum check: 77.274) |
| wall difference of means (clean) | -0.741 (device -0.501; remainder host / idle -0.240) |

#### single_p131072

Ledger (additive, mean over runs on each run's slowest chip; ms a chunk):

| item | ms |
|---|---|
| bf16 device total (mean) | 75.844 |
| engram_rows | bringup.ds41.high_bw_all_gather 24x1x16384x320 u8 · 532480x320 u8 | +0.488 |
| engram_rows | bringup.ds41.high_bw_all_gather 16384x320 u8 · 532480x320 u8 | -0.452 |
| compressor | bringup.ds41.high_bw_all_gather 512x512 bf16 · 4096x512 bf16 | -0.218 |
| compressor | bringup.ds41.high_bw_all_gather 1024x512 bf16 · 8192x512 bf16 | -0.098 |
| compressor | untilize_with_unpadding 4096x512 bf16 | -0.095 |
| compressor | reshape 4096x512 bf16 | -0.076 |
| engram_rows | 16-BIT PACK (bringup.ds41.ckv_bfp4_rows) | -0.075 |
| compressor | bringup.ds41.ckv_bfp4 512x512 bf16 · 512x320 u8 | +0.073 |
| ffn_residual | bringup.ds41.layer_send 192x512 bf16 · 192x512 bf16 | +0.069 |
| attention | 16-BIT PACK (bringup.ds41.ckv_bfp4_rows) | -0.060 |
| compressor | untilize_with_unpadding 8192x512 bf16 | -0.051 |
| compressor | bringup.ds41.high_bw_all_gather 512x128 bf16 · 4096x128 bf16 | +0.041 |
| experts | bringup.ds41.moe_block.moe_head 1024x1280 bf16 · 2661120x32 bf16 | +0.040 |
| compressor | bringup.ds41.ckv_bfp4 1024x512 bf16 · 1024x320 u8 | +0.025 |
| attention | bringup.ds41.chunk_program 24x1x16384x320 u8 · 256x320 u8 | +0.025 |
| every other op (105 rows) | -0.026 |
| = bfp4_rows device total (mean) | 75.452 (sum check: 75.452) |
| wall difference of means (clean) | -1.690 (device -0.392; remainder host / idle -1.298) |

The 4x2k@1M wall difference of means (+5.47) comes from single stalled runs: the 4-bit maximum is 194.19 ms. The
medians (-0.24) and the paired median (-0.19 [IQR -0.75, +0.28]) are the robust numbers.

### Host side: launches and host ms of the format's own ops

| cell | launches a chunk (all calls) 16-bit -> 4-bit | format-only ops: launches, host ms a chunk 16-bit -> 4-bit | wall - device (clean wall median - profiled device median) |
|---|---|---|---|
| 4x2k@1M | 701 -> 699 | 32 -> 30, 2.696 -> 3.459 (+0.763) | 10.21 -> 11.08 (+0.87) |
| 8x1k@1M | 695 -> 693 | 32 -> 30, 2.643 -> 3.503 (+0.860) | 10.86 -> 11.12 (+0.26) |
| 4x2k@131k | 664 -> 662 | 31 -> 29, 2.869 -> 3.308 (+0.440) | 9.56 -> 9.96 (+0.41) |
| single@1M | 672 -> 655 | 31 -> 14, 2.361 -> 1.221 (-1.140) | 7.97 -> 8.35 (+0.38) |
| single@131k | 657 -> 637 | 34 -> 14, 2.291 -> 0.718 (-1.572) | 8.74 -> 8.09 (-0.66) |

At 4x2k@1M, the 4-bit-only host items, largest first (host ms a chunk):
- `compressor | mesh_partition 4096x1` 0.817, and `mesh_partition 8192x1` 0.204. Together that is 1.02 ms for 4
  calls of `ttnn.mesh_partition(keep, dim=2, cluster_axis=SP_AXIS)` in `packed_glued.GluedCall._compress`.
- The record copy: 0.562 (attention) + 0.387 (compressor tails).
- `multiply 512x512` 0.286 and `ckv_bfp4 512x512` 0.286.
- The 16-bit-only items it removes: `untilize 4096x512` 0.395, `multiply 4096x512` 0.332, the attention pack 0.287,
  `update_padded_kv_cache_targets` 0.278, `embedding 8192x256` 0.269.
- Device: `mesh_partition` costs 0.004 ms a chunk. It is host-bound only (0.20-0.27 ms a call).

## 6. Every place data is copied, converted or moved twice (4-bit path)

| where | what | cost a chunk (4x2k@1M; 8x1k@1M; single@1M) | needed? (quoted code) |
|---|---|---|---|
| `history_gather._copy_records` | the slab's records -> the record buffer `loc` (a byte copy of what the slab holds) | 0.818; 1.638; 0.355 ms device, 0.56 ms host | Yes, as the code stands: "The record buffer, not the slab, is what the owned send and the gather engine read: they address an interleaved [1, 1, R, 320] buffer, the slab is ND-sharded" (history_gather.py:437). Reading the slab in place measured slower in SR.1: drain 5.9 / 7.0 ms against 1.08 (results/SR.1_report.md, STEP 2), one 320 B read a row a destination. The 16-bit path makes the same move and converts on top (the pack, 1.441; 2.638; 0.479). |
| tails (`owned_tails_prepare` -> `_copy_records`) | the chunk's own 512 / 1024 rows -> `loc` | 0.004-0.007 ms a call, 3 calls | The same reason. |
| `TtServedRows._write_gathered_records` / `_lane_rows` | the gathered natural-order records -> server order (`record_rows`: `ds41.embedding`, a new tensor) -> `update_padded_kv_cache(_targets)` into the slab | embedding 0.035 + 0.019, update 0.015 + 0.007 ms (4x2k@1M) | Yes: the served cache stores the server's order, a permutation of the natural rows. `update_padded_kv_cache` writes contiguous rows of its input: "slab = record_rows(idx, recs, g.w, self.ratio) ... self._put_into(self.slab, slab, start, end)" (compressor.py:894-906). 16-bit does the same with bf16 rows: embedding 0.061 + 0.025, update 0.017 + 0.008. |
| `GluedCall._compress` / `TtServedRows.write_records` | own rows -> records (`ckv_bfp4`), then `all_gather` of the records over SP | encode 0.073 + 0.025, gather 0.093 + 0.045 ms | Yes: one encode a chunk ("encoded ONCE into records", packed_glued.py:773). The gather moves 320 B a row instead of 1024 B: 16-bit's `all_gather` of bf16 rows is 0.166 + 0.100. |
| `TtCompressor._rotate` (replay) | gathered records rotated by two page copies | not in these cells (resumed chunks only) | Yes: the replay offset is a runtime value ("the rotation as two page copies (the replay offset a runtime value)", compressor.py:1627). |

Nothing is converted twice on the 4-bit path. The only conversion is the one encode a chunk (`own_records`). The
16-bit path converts at every history read (the pack).

## 7. What was not changed, and why

- **No model, fork or setting change.** The brief: "If it is at parity or faster everywhere within the spread, say
  so with the table and change nothing." Sections 1 and 4 show exactly that.
- **Measured opportunities, not taken in this step** (each needs its own step and measurement):
  1. The 4 `ttnn.mesh_partition` host calls in `GluedCall._compress` cost 1.02 ms of host a packed chunk. It is the
     largest 4-bit-only host item. The SP row's part of the keep could be a load-time per-row slice, or part of the
     multiply.
  2. `page_copy_many(grid=...)` passes 32 segment slots (64 tensors) a call: 0.19 ms host a call against 0.10 for
     the 16-bit pack. Its first call of the chunk is on the device's critical path (section 4, 4x2k@1M).
  3. The copy moves 320 B pages at 150 GB/s read + write a chip, and 86 GB/s on the single path's 16000-row calls.
     Larger reads per NoC transaction would shorten it.
- **Tests and the gate.** The format's correctness tests (`test_compress_kv_served.py`) are the gate's. This step
  added measurement code: `tests/perf/test_sr2_forensic.py`, `tests/perf/sr2_lib.py` and `tests/perf/sr2_analyze.py`.
- **One test fix (no model change).** At the spec's 5120-token chunk the gate's `test_compress_kv_served.py` failed
  in `test_owned_gather_served` ("P.77: no local record buffer", 480) and `test_engine_gather_served` ("PF.2: a
  history buffer of another slab size", 400, 480).
  - Cause: SR.1 extended these two tests and ran them only at BRINGUP_CHUNK=8192. Both use S's slab rows R for U's
    buffers. U's own slab is rounded up to lcm(32, stripe / r) rows: `own_rows = -(-self.crows // unit) * unit`
    (compressor.py:656). That gives 480 rows at chunk 5120. S's engine-style slab holds crows = 400. At 8192 both are
    640, so the bug did not show.
  - Fix: each side is checked with its own rows and its own record buffers. The byte comparison S == U on rows
    [0, h) is unchanged.
  - The unit now passes, 9 tests (DS41-603).
