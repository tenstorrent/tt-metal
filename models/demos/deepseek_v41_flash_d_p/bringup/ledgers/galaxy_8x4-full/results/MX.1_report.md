# MX.1: the free-order shared expert onto its owner rows without the extra TP all_to_all

OWNER 2026-12-04 perf (PK.1 fix 1). galaxy_8x4 (Blackhole, FABRIC_2D_TORUS_XY: the TP axis is a ring of 4), chunk 8192,
layers 0-20 (DECODER_SKIP=decode), the gate's packed switches. Switch: `MOE_SHARED_OWNER_MOVE` (tt/settings.py,
call-time): `all_to_all` = the path before MX.1 (default until accepted), `fused` = the change. Fork option:
`MoEBlockConfig.shared_owner_tail` (ttnn.bringup.ds41.moe_block, moe_tail's owner-rows tail).

## Answer

- **The move costs ~0.72 ms of exposed device time a chunk** (36 us a layer x 20 layers), the same in every packing,
  history and kind (Table 2). The all_to_all's rt-summed time on the slowest chip (2.3-3.1 ms) is mostly that chip
  waiting for its TP row's peers.
- **Chosen design: the move inside the MoE tail** (moe_tail's all-to-all plan run the other way). One native program
  replaces all_to_all + to_layout + add. The shared expert's column blocks travel to their owner chips while the
  workers tilize the combine's rows; then the same bf16 add.
- **Bits unchanged, by construction and by test:** the same values move and the same FPU add runs. The op test is
  byte-equal to the old three ops on every chip at chunk 8192 and 5120 (Table 4). The adds that make a row's shared
  expert stay in the column reduce-scatter, in their column block's ring order, so bits stay placement-independent.
- **Device time per chunk (fused vs all_to_all, same load, same chunks):**
  - Whole chunk: lower in 15 of 16 cells, -0.25..-2.56 ms, typically -0.7..-1.0 ms. The one +0.10 ms is noise.
  - The changed ops alone (median chip): 2.38-2.52 -> 1.71-1.86 ms, -0.6..-0.7 ms in every cell.
  - The changed ops on the TP row's last-arriving chip: 2.1-2.7 -> 1.48-1.51 ms.
  - Host: -40 launches a chunk (3 ops -> 1 a layer). Walls are lower in 14 of 16 cells, -0.3..-10.1 ms. They are noisy:
    spreads reach 37 ms.
- **Accuracy with fused on:** determinism, chunk8192_reference, fast tier (26 segments) and deep sweep (484 segments)
  pass. Glued == alone and the served caches are identical. no_rebuild and the four walls ladders pass (section
  "Accuracy").

## 1. The data movement, per chip (8x4, chunk 8192)

An SP row r (mesh row) holds 1024 tokens. TP chip c owns rows [256c, 256c + 256) of its SP row, the OWN_ROWS layout.

| step | what chip (r, c) holds / does | bytes a chip |
|---|---|---|
| head, columns scatter (MOE_HEAD_ORDER=free) | se[1024 rows of SP row r, columns 1280c ..]: each row's 4 partials added in column block c's ring order | 2.5 MiB out (DRAM) |
| move (today: all_to_all in 3 -> out 2; fused: the tail's ports) | sends rows [256p, 256p + 256) x its 1280 columns to chip (r, p), for each p != c; receives its owner rows' other 3 column blocks | 3 x 640 KiB out, 3 x 640 KiB in |
| owner rows | y_own (combine, row-major [256, 5120]) + se owner rows [256, 5120] | 2.5 MiB + 2.5 MiB in, 2.5 MiB out |

On the 4-ring, chip c reaches c +- 1 in one hop and c + 2 in two hops. The tail's TailSchedule sends the distance-2 block
forward, on 2 links a direction.

**Segments do not change the move.** Every packing moves the same 1.875 MiB a chip. The move is positional (a column
block's values to their row owner) and never adds across rows, so a TP row holding two segments (4x1792s) is no
different from one holding one.

| packing | segments -> chips (chip q = 4r + c) | TP rows with 2 segments |
|---|---|---|
| 1x8k | 0-31 | none |
| 4x2k | seg k: chips 8k .. 8k + 7 (SP rows 2k, 2k + 1) | none |
| 4x1792s | 0-6, 7-13, 14-20, 21-27, 28-31 (the 5th, 1024 tokens) | rows 1, 3, 5 (chips 4-7, 12-15, 20-23) |
| 8x1k | seg k: SP row k (chips 4k .. 4k + 3) | none |

## 2. The all_to_all's exposure (before the change)

Probe: `tests/perf/test_mx1_se_move_exposure.py`, one 21-layer load on the resident runner. Real-time profiler, 3 runs a
cell. Stamps are per-chip [start, end] of the tagged device-operation ids.

The metrics:
- **rt slowest chip:** the slowest chip's summed program time, which includes waiting for peers.
- **median chip:** the median over the 32 chips.
- **exposed:** per layer, the TP row's last-arriving chip's duration, then the worst row; summed over 20 layers. This is
  what the move takes once every chip of the row is in. Each TP row is its own all_to_all group.

Pass 1 and pass 2 are separate loads. The two passes agree within 0.01 ms.

| packing | kind | history | rt slowest chip (ms) | median chip | exposed | pass 1 exposed |
|---|---|---|---|---|---|---|
| 1x8k | steady | 51,200 | 2.67 | 1.10 | 0.72 | 0.716 |
| 1x8k | resumed | 51,200 | 2.77 | 1.14 | 0.71 | 0.718 |
| 4x2k | steady | 51,200 | 2.67 | 1.07 | 0.72 | 0.719 |
| 4x2k | resumed | 51,200 | 2.47 | 1.05 | 0.71 | 0.717 |
| 4x1792s | steady | 51,200 | 2.43 | 1.03 | 0.72 | 0.717 |
| 4x1792s | resumed | 51,200 | 2.41 | 0.99 | 0.71 | 0.714 |
| 8x1k | steady | 51,200 | 2.77 | 1.09 | 0.71 | 0.716 |
| 8x1k | resumed | 51,200 | 2.65 | 1.02 | 0.73 | 0.722 |
| 1x8k | steady | 1,024,000 | 2.77 | 1.09 | 0.71 | 0.717 |
| 1x8k | resumed | 1,024,000 | 3.05 | 1.12 | 0.71 | 0.718 |
| 4x2k | steady | 1,024,000 | 2.32 | 1.01 | 0.72 | 0.719 |
| 4x2k | resumed | 1,024,000 | 2.28 | 1.04 | 0.72 | 0.717 |
| 4x1792s | steady | 1,024,000 | 2.42 | 1.02 | 0.72 | 0.717 |
| 4x1792s | resumed | 1,024,000 | 2.37 | 1.05 | 0.72 | 0.718 |
| 8x1k | steady | 1,024,000 | 2.51 | 1.08 | 0.72 | 0.717 |
| 8x1k | resumed | 1,024,000 | 2.63 | 1.08 | 0.72 | 0.720 |

**A timing-only "skip" side was tried and is unusable (DS41-492).**
- Pass 1 replaced the move with an unwritten tensor. Its garbage reached the next layers' routers and the device time
  rose by up to +128 ms.
- Pass 2 used a persistent zero tensor instead. Its device time still differs by -0.9..+8.7 ms from the real path,
  because the layer output without the shared expert routes differently.
- The MoE's time depends on the data, so no skip side isolates the move. The stamps above, and the fused side (same
  values, same routing), are the measurements.

## 3. The design chosen and why (and the others)

| design | what | verdict |
|---|---|---|
| **C. the move inside the MoE tail (chosen)** | moe_tail's all-to-all plan the other way: each port reads its chip's column block of every other chip's owner rows straight from the head's output and sends it into that chip's landing buffer (the all-to-all's runs, readies, arrival counts). Once a port's arrivals are in, it signals the workers of the other column blocks. The workers tilize y_own ahead meanwhile, then add (own block from the columns, others from the landing buffer) and write the owner rows | 3 ops -> 1. The move overlaps the tilize, which reads the combine's rows. Same values, same add (fp32_dest_acc_en off, the old ttnn.add's): bit-identical. Reuses a tested fabric plan whose block shape is the same (8 row tiles x 40 tile columns, transposed). Native C++ |
| A. the column RS's destination map permuted to the owner rows (in the head) | the last ring step's sum for (row block p, column block c) is made on chip c, so landing it on p is one more hop of 3/4 of the data | The final tiles sit on the head's matmul cores, which have no fabric connection, so the hop goes through the RS's port cores as an extra send phase. The head (288 us a layer) then ends after the move. Making the last add happen on p instead makes the order depend on the owner (placement-dependent) unless both the accumulator and chip c's partial travel (more bytes). Same bytes as C, inside a ~16k-line op on the critical path: rejected |
| B. the move inside the combine (routed_experts_combine) | the se column blocks sent by the combine's ports while the experts compute (~1.04 ms a layer) | Would hide the move fully. But the combine's landings are row-oriented L1 rings with credits into its accumulators, so se tiles need a new DRAM landing path, a fence at the op's end and a second port stream. to_layout + add (70 us a layer) would stay. More work for less: it saves the move only (~36 us exposed a layer), C saves the move's exposure and two ops |
| D. the shared expert added after the combine on the owner | the add on the owner, with the move folded somewhere | C is this: the add after the combine, on the owner, with the move inside the same op |
| E. the source order for one-segment chunks | 1x8k's placement is fixed | Not asked. A request's bits would then differ between a one-segment and a packed chunk (PK.1's cheap alternative), and it does nothing for 2+ segments |

Core map (rule 18): no matmul. The tail's workers are hidden_tiles / worker_columns = 20 cores (tilize + add + write).
The ports are one core per (direction, link), the existing all-to-all tail's port cores. Full grid, no cap needed.

Kernels: `moe_tail/device/kernels/all_to_all/owner_worker_reader.cpp`, `owner_tilize_add_compute.cpp`,
`owner_worker_writer.cpp`. The port kernels `port_staging_reader.cpp` / `port_fabric_sender.cpp` take compile-time
`owner_rows`; off, their programs are as before.

## 4. Device time of the changed ops, before / after

Pass 2: one load with three call-time sides per cell (base = all_to_all, fused, skip), the same chunks.
- **device:** the slowest chip's summed program time, a chunk, median of 3 rt runs.
- **changed ops:** base = all_to_all + to_layout + add; fused = moe_tail.
  - median chip: per chip summed over 20 layers, then the median.
  - exposed: per layer, the TP row's last-arriving chip's span, then the worst row; summed.
- **wall:** median of 5 clean walls (spread).

| packing | kind | history | device base | device fused | delta | changed ops median chip base / fused | changed ops exposed base / fused | wall base / fused (spread) |
|---|---|---|---|---|---|---|---|---|
| 1x8k | steady | 51,200 | 79.47 | 78.76 | -0.70 | 2.48 / 1.85 | 2.50 / 1.49 | 98.9 (26.5) / 88.8 (37.5) |
| 1x8k | resumed | 51,200 | 80.60 | 80.15 | -0.44 | 2.52 / 1.86 | 2.74 / 1.49 | 92.2 (2.3) / 90.9 (28.7) |
| 4x2k | steady | 51,200 | 83.91 | 83.07 | -0.84 | 2.46 / 1.82 | 2.45 / 1.50 | 97.1 (0.6) / 96.0 (7.6) |
| 4x2k | resumed | 51,200 | 83.93 | 82.74 | -1.19 | 2.43 / 1.79 | 2.12 / 1.50 | 96.0 (25.2) / 95.7 (7.4) |
| 4x1792s | steady | 51,200 | 85.39 | 84.43 | -0.96 | 2.41 / 1.71 | 2.12 / 1.49 | 97.2 (3.5) / 95.9 (1.9) |
| 4x1792s | resumed | 51,200 | 85.06 | 83.93 | -1.14 | 2.38 / 1.74 | 2.12 / 1.49 | 97.3 (3.3) / 95.1 (1.3) |
| 8x1k | steady | 51,200 | 87.73 | 86.80 | -0.93 | 2.47 / 1.81 | 2.25 / 1.48 | 102.7 (0.7) / 101.2 (1.0) |
| 8x1k | resumed | 51,200 | 87.20 | 86.52 | -0.69 | 2.40 / 1.76 | 2.13 / 1.49 | 101.9 (0.5) / 101.2 (24.1) |
| 1x8k | steady | 1,024,000 | 102.25 | 101.40 | -0.85 | 2.46 / 1.81 | 2.64 / 1.51 | 112.1 (12.7) / 112.8 (2.3) |
| 1x8k | resumed | 1,024,000 | 103.44 | 102.96 | -0.48 | 2.50 / 1.82 | 2.47 / 1.50 | 114.0 (3.1) / 113.6 (1.6) |
| 4x2k | steady | 1,024,000 | 107.50 | 104.94 | -2.56 | 2.39 / 1.81 | 2.66 / 1.50 | 118.4 (3.7) / 117.1 (19.4) |
| 4x2k | resumed | 1,024,000 | 105.17 | 104.36 | -0.81 | 2.42 / 1.75 | 2.12 / 1.48 | 116.9 (1.4) / 116.5 (1.9) |
| 4x1792s | steady | 1,024,000 | 107.65 | 107.40 | -0.25 | 2.39 / 1.76 | 2.12 / 1.48 | 119.0 (1.5) / 118.5 (1.1) |
| 4x1792s | resumed | 1,024,000 | 107.09 | 107.19 | +0.10 | 2.43 / 1.77 | 2.12 / 1.50 | 120.7 (3.9) / 118.9 (15.7) |
| 8x1k | steady | 1,024,000 | 114.34 | 112.38 | -1.97 | 2.46 / 1.78 | 2.11 / 1.49 | 125.6 (1.2) / 124.6 (1.8) |
| 8x1k | resumed | 1,024,000 | 113.69 | 112.97 | -0.72 | 2.46 / 1.74 | 2.29 / 1.49 | 125.2 (2.9) / 125.3 (0.8) |

Reading:
- The changed ops save 0.6-0.7 ms a chunk on the median chip in every cell.
- The fused tail's exposed time is flat at 1.48-1.51 ms (74-75 us a layer). Before, it was 2.1-2.7 ms: the move's
  36 us plus to_layout and add, serial.
- Whole-chunk device deltas are larger than the changed ops' in some cells (-2.56, -1.97). That is the slowest chip's
  peer wait moving, within the cells' run-to-run noise (rt runs differ by up to 4 ms at 1M).
- Expected in BREADCRUMBS (before the change): device -0.6..-1.2 ms a chunk. Measured: changed ops -0.6..-0.7 (median
  chip), -0.6..-1.2 (exposed); chunk -0.25..-2.56 (median of the 16 cells -0.84).

**Op test** (`tests/moe_block/test_shared_owner_tail.py` via `tests/test_moe_tail_owner_rows.py`, the mesh only, no
model):

| chunk | owned rows a chip | chips differing vs all_to_all + to_layout + add | placement vs host owner rows | 3 calls byte-equal (re-armed words) |
|---|---|---|---|---|
| 8192 | 256 | 0 of 32 | 0 of 32 differ | yes |
| 5120 | 160 | 0 of 32 | 0 of 32 differ | yes |

## Accuracy (MOE_SHARED_OWNER_MOVE=fused, the final code)

| unit | how | result |
|---|---|---|
| test_determinism | gate --check --unit, DS41_MOE_SHARED_OWNER_MOVE=fused | PASS |
| test_chunk8192_reference | gate --check --unit, fused | PASS |
| test_packed_fast_tier | gate --check --unit, fused | PASS: 26 segments vs alone, outputs 0 (max diff 0.0), served 0, acks 0, bystanders 0, 0 builds after warm-up, 136.4 s (compile 9.8 s) |
| test_packed_deep_sweep | gate --check --unit, fused | PASS: 484 segments vs alone, outputs 0 (max diff 0.0), served 0, 0 builds after warm-up in 183 serving calls |
| test_no_rebuild, test_packed_walls x 4 packings | orchestrator measure --task MX.1 (A/B on side) | rc 0 each |

The fast tier's first try failed only its wall limit: 356 s > 330 s, compile 93.9 s. It was the first process after
the C++ rebuild, so the JIT kernel cache was cold. PF.4's units log shows the same thing: 375.8 s cold, then 134.0 s
and 139.5 s. Every correctness assertion of that try passed (outputs 0, served 0, 0 builds). The re-run on a warm cache
passed at 136.4 s.

The placement-independence checks are the glued oracle's: test_packed_fast_tier compares every segment with its alone
run, and test_packed_deep_sweep compares the served caches. Both are bit-identical with the change on.

## Serving (rule 20)

- No per-chunk value enters the change. The tail's program depends on the chunk's shape only: one program per (mesh,
  chunk), one row block, no padded span.
- Segment layouts do not reach it: the shared expert's columns are computed for every row, as before.
- Every address patches on a cache hit (the moe_tail args table).
- Both switch values are warmed: runtime.compile runs the first glued layout again with the other value
  (`force_owner_move`).
- The persistent arrival / ready / landed words count back to 0 every call. The op test shows three calls byte-equal.

## Re-run

    # exposure + A/B (one load; MX1_SIDES=base,fused,skip by default):
    BRINGUP_CHUNK=8192 <the gate's packed switches> DS41_ENGRAM_TABLE=resident MX1_POS=51200,1024000 \
      MX1_OUT=/scratch/$USER/mx1/exposure_pass2.json scripts/run_safe_pytest.sh --run-all --no-precompile \
      models/demos/deepseek_v41_flash_d_p/tests/perf/test_mx1_se_move_exposure.py
    # the op test (mesh only):
    scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_moe_tail_owner_rows.py

Raw data: `/scratch/dnijemcevic/mx1/exposure_pass1.json` (base stamps; its skip side is the invalid one),
`exposure_pass2.json` (base / fused / skip).
