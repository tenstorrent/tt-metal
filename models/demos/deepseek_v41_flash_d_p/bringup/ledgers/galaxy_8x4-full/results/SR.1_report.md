# SR.1: why the 4-bit served KV was slower than 16-bit at 4x2k / 1M, and the fix

Owner brief 2026-12-21 (attempt 4). Overseer notes OV-172, OV-173, OV-174.

**Cause (measured).** RG.1's record copy ran on 4 cores a chip. That copy is `history_gather._copy_records`:
`page_copy_many`, i.e. `chunk_program` PAGE_MULTI, with `NCORES = 4` cores in a row, one 320 B page at a time through
the ND-sharded slab's accessor. It cost 3.99 ms device a 4x2k chunk at 1M (3 calls, 1.33 ms each). The 16-bit path's
pack of the same rows, `ckv_bfp4_rows_targets` (read bf16, convert, write records), cost 1.43 ms (0.48 ms a call),
because it runs on the whole data-movement grid. The slow copy also delayed the gather engine's walk: its drain grew
from 0.58 to 2.28 ms. As the owner said, a read-convert-write is not slower than a copy of the same rows. The copy here
was simply on 4 cores.

**Fix.** The same copy now runs on the data-movement grid the pack used (`tt/cores.dm_grid`: the whole compute grid, or
a gather-hide region's compute sub-device inside one). Its per-call values are common runtime args.
- Fork `ttnn.bringup.ds41.chunk_program` PAGE_MULTI: optional plan consts `(grid x, grid y)`. Without them the program
  is unchanged for every other caller.
- Measured: the copy costs 0.82 ms a chunk (0.27 ms a call), less than the 16-bit pack. The engine drain is back at its
  16-bit level.

**Not taken: reading the served slab in place (the owner's "no copy" direction).** I built it, the bytes were right,
and it measured slower; numbers below. The owned send and the gather engine send each source row once per destination
chip (G - 1 = 7 in a 4x2k group), in DRAM-bank runs of up to 19 rows a 6 KB packet. A record buffer gives one read per
packet. The served slab is ND-sharded with 16-row shards, round-robin over the banks, so a bank run of the destination
is one 320 B read per row. In place that is ~336 k single-row reads a chunk a chip (16 000 rows x 7 destinations x 3
sources) on the gather column's few port cores. Staging the rows once, on ~120 cores, is cheaper. The in-place
variant is kept as a patch for the owner: `/scratch/dnijemcevic/sr1/sr1_inplace_read.patch`. It contains kernels
`read_run` (stateful NoC reads), `history_gather.SlabRows`, and the derive kernel adding each segment's slot rows from
launch values.

## STEP 1: per-op profile, one 4x2k chunk at 1M, COMPRESS_KV_SERVED=bf16 vs bfp4_rows (HEAD code, one load)

Setup:
- Real-time profiler (`testing/profiler enable(rt=True, calls=True)`), the slowest chip's ms summed over the layers,
  median of 3 profiled runs; walls are the median of 6 clean runs.
- Harness: `tests/perf/test_sr1_served_profile.py` (test_pk82_seg_profile's packed ladder chunk). Each side allocates
  its own KV cache and states inside its switch, all in one model load.
- Layers 0-20 under DECODER_SKIP=decode, 8x4 Blackhole, BRINGUP_CHUNK=8192, the gate's packed env.
- Log: `resident/logs/20261221-163413.run0.log`; json `/scratch/dnijemcevic/sr1/profile_step1.json`.

| 4x2k @ 1024000 | bf16 | bfp4_rows (HEAD) | delta |
|---|---|---|---|
| wall (median of 6) | 102.1 ms | 103.4 ms | +1.3 |
| device (median of 3) | 91.76 ms | 94.90 ms | +3.14 |
| section attention | 27.55 | 30.46 | +2.91 |
| section history_gather | 0.81 | 2.40 | +1.58 |
| section compressor | 2.42 | 1.96 | -0.46 |

The attention section's ops side by side (calls, ms a chunk, ms a call):

| op | bf16 | bfp4_rows (HEAD) | delta |
|---|---|---|---|
| `bringup.chunk_program` (RG.1's `page_copy_many`, 4 cores) | 0 | 3, 3.991 (1.330) | **+3.991** |
| `ds41.ckv_bfp4_rows_targets` (16-bit path's pack, DM grid) | 3, 1.425 (0.475) | 0 | **-1.425** |
| `ds41.sparse_sdpa` | 20, 8.212 (0.411) | 20, 8.176 (0.409) | -0.036 |
| `ds41.grouped_matmul` | 40, 7.057 (0.176) | 40, 7.048 (0.176) | -0.009 |
| `ds41.unpack_fp8_rows_targets` | 3, 3.503 (1.168) | 3, 3.508 (1.169) | +0.005 |
| `ds41.rotary_embedding_indexed` | 40, 3.619 (0.090) | 40, 3.615 (0.090) | -0.004 |
| `linear` | 20, 3.178 (0.159) | 20, 3.175 (0.159) | -0.003 |
| `ds41.high_bw_all_gather` | 1, 0.171 | 1, 0.166 | -0.005 |
| `multiply`, `concat` | 0.031 | 0.031 | 0 |
| history_gather: `bringup.gather_engine` (drain launches) | 43, 0.580 (0.013) | 43, 2.284 (0.053) | **+1.704** |

The +3 ms is the record copy, +2.57 net of the pack it replaced, plus the gather engine's longer drain, +1.70.

What overlaps with what:
- The copy and the pack run on the compute queue before the gather-hide regions, as `_Traced("pack")` items in the
  attention section's `owned_prepare` / `owned_tails_prepare`.
- The gather engine walks in the gather column beside the region's compute. A history piece's walk starts only once
  its pack (here, the copy) is done. The rest is sent at the deadline drain, which is what the history_gather section
  books.
- A slower copy therefore costs twice: its own time, and less engine work hidden under compute.
- Section bookings under sub-devices are approximate (K-83). The per-op rows and the device totals agree on the sign
  and size.

Other sections moved by noise: MoE ops +/-0.5 ms, which this format does not touch. The compressor section is
0.46 ms faster with records, as PW.1 measured.

At 1x8k @ 1M there is no regression (device 90.61 bf16 / 89.89 bfp4_rows, wall 99.6 / 98.9).

## STEP 2: the fix and what was tried

| variant (one load each, both formats) | 4x2k @1M wall bf16 -> bfp4 | device bf16 -> bfp4 | gather_engine drain bfp4 |
|---|---|---|---|
| HEAD: 4-core copy (STEP 1) | 102.1 -> 103.4 | 91.76 -> 94.90 | 2.28 |
| in place, one read a row (`resident/logs/20261221-170343`) | 101.9 -> 118.6 | 92.00 -> 95.62 | 5.94 |
| in place, stateful reads, one address a shard (`.../20261221-171047`) | 101.1 -> 112.0 | 91.71 -> 95.03 | 7.03 |
| copy on the DM grid, per-core args (`.../20261221-171930`) | 102.6 -> 102.4 | 92.95 -> 92.61 | 1.08 |
| **copy on the DM grid, common args (shipped; `.../20261221-172739`)** | 102.3 -> 101.3 | 91.72 -> 92.05 | 1.23 |

The shipped code in every cell: both formats in one load, 8 clean walls (median) and 3 profiled runs (median device).
Log `resident/logs/20261221-172739.run0.log`, json `/scratch/dnijemcevic/sr1/profile_common.json`.

| cell | wall bf16 -> bfp4_rows | device bf16 -> bfp4_rows | device runs bfp4_rows |
|---|---|---|---|
| 4x2k @ 131072 | 88.4 -> **85.4** | 77.34 -> **76.91** | 76.75, 77.04, 76.91 |
| 4x2k @ 1024000 | 102.3 -> **101.3** | 91.72 -> 92.05 | 92.01, 94.98, 92.05 (bf16 91.72, 92.10, 91.48) |
| 1x8k @ 131072 | 85.8 -> **83.9** | 76.36 -> **75.74** | 75.74, 75.61, 76.63 |
| 1x8k @ 1024000 | 99.4 -> **98.2** | 91.69 -> **90.30** | 90.56, 90.30, 90.04 |

4x2k @ 1M, per op (shipped):
- The record copy (`chunk_program`, 3 calls) costs 0.817 ms. The 16-bit pack it replaces cost 1.420 ms.
- The engine drain is 1.23 ms (bf16 0.63). The earlier DM-grid run had 1.08 against 1.14. This is K-83's booking
  jitter of the gather section.
- Device at 4x2k @ 1M is at parity: -0.34 ms in the per-core-args run and +0.33 ms here, within the run-to-run spread
  (one bfp4 run 94.98).
- Walls are equal or faster in every cell.

Against the brief's 16-bit numbers (IX.7 2026-12-16: device 93.26, wall 106.8 at 4x2k @ 1M), bfp4_rows is now 92.05 /
101.3. The brief's 4-bit numbers (95.23 / 108.1) became 92.05 / 101.3.

Common args vs per-core args: the per-core variant sent 21 words to each of ~120 cores a call. At 4x2k @ 131072 its
host gap (wall - device) was 1.9 ms over bf16's (9.8 vs 7.9 ms); with common args it is 8.5 vs 11.1 ms at 131072 and 9.3 vs 10.6 ms at 1M (4x2k, bfp4_rows vs bf16).

## Correctness
`SR.1#test_compress_kv_served` (`gate --check --unit`, mesh only, 8x4) checks the owned gather and the gather engine
against U's 16-bit packs. In the extended cases the S caches sit at nonzero slots (2 / 0 / 1; the engine at 1) and
layer row 1 of one engine-style slab `[slots x layers, 1, R, 320]`, with decoy records in the other (slot, layer)s.
- Every chip's history rows are byte-identical to the bf16 pack's, and each chip holds only its own segment's history.
- The engine's record buffer is byte-identical to U's pack.
- 5 record copies a group are made, 0 for U.
- The bf16 path is untouched; its code is guarded on `_served_records`.

The packed model units are in the gate.

## Rule notes
- Rule 18, core map: the record copy is data movement only (no matmul) on every core of `dm_grid`. The gather
  engine's and the owned send's cores are unchanged.
- Rule 20, per-chunk values: the copy's source row (slab.batch x R + a), destination row and row count are common
  runtime args of the PAGE_MULTI program, patched a call. The program key holds the geometry, segment count and grid
  only. No host table.
- Non-model changes: none. All changes are in the model, its tests, and its own fork folder `ttnn/ttnn/bringup/ds41`.
