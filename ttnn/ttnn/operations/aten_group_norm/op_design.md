# Operation Design: aten_group_norm

## ATen layer (aten_group_norm.py) — read this first

aten_group_norm is torch's `native_group_norm` / `group_norm` on device tensors (op_requirements.md: definition,
contract, refinement queue). It was not generated: Phase 0 adopted tt-op-lib's generated `gen_group_norm` as its
engine. This section describes the ATen layer; everything after it is the engine's own design document, adopted
unchanged (in it, "gen_group_norm" is the engine, "SUPPORTED / validate()" are the engine's native-API registry, now
`NATIVE_SUPPORTED` / `validate_native` in aten_group_norm_engine.py, and its golden suite
`eval/golden_tests/gen_group_norm/` is not in this tree: the op's golden suite is `eval/golden_tests/aten_group_norm/`).

| File | Role |
|------|------|
| `aten_group_norm.py` | Public entry `aten_group_norm(x, weight, bias, N, C, HxW, group, eps, *, return_stats=True, memory_format="contiguous", memory_config=None) -> (out, mean, rstd)`; the op's registry (INPUT_TAGGERS, SUPPORTED, EXCLUSIONS, validate()); the fixed compute config; the dispatch to a program path. |
| `aten_group_norm_engine.py` | The adopted engine: plan (work split, regimes, knobs), program cache, `gen_group_norm(...)` (native ttnn.group_norm argument list). |
| `aten_group_norm_program_descriptor.py` | The engine's CBs, kernels and runtime arguments, built from the plan. |
| `kernels/aten_group_norm_{reader,compute,writer}.cpp` | The engine's kernels (root and worker variants of one source each). |
| `kernels/adopt_compat_{compute,dataflow}.hpp` | Op-local shim: helper overloads this tt-metal base lacks, forwarded to its forms. |
| `adopted/` | The engine's history in tt-op-lib (changelog, op_requirements, verification report) and the adoption probe. |

Call path (Phase 0): `validate()` (contract → `ValueError`; cell outside SUPPORTED → `UnsupportedAxisValue`) →
memory_format "channels_last" (x is the NHWC buffer `(N, 1, HxW, C)`), no weight / bias, return_stats False →
`gen_group_norm(x, num_groups=group, epsilon=eps, weight=None, bias=None, memory_config, core_grid=1×1, inplace=False,
output_layout=TILE, compute_kernel_config=HiFi4 / fp32 DEST / exact)` → one `ttnn.generic_op` → `(out, None, None)`.
The 1×1 core grid only fixes the engine's native weight / bias packing (n = 1: plain channel order padded to 32); its
default would call `ttnn.determine_expected_group_norm_dram_grid_size`, whose binding this base lacks. The work split
is the plan's (whole device grid).

Refinement 1 (done): bfloat16 channels_last is torch-grade (the float32 result rounded once): the engine's
`EXACT_STATS` / `EXACT_NORMALIZE` path, section *Exact statistics (aten_group_norm Refinement 1)* below.

Refinement 2 (done): the ATen entry on that path. weight / bias are passed as given, `(C,)` TILE tensors read by the
root's reader; with return_stats=True the entry allocates mean / rstd `(N, group)` (x's dtype, TILE, memory_config)
and the same program writes them (`gen_group_norm(..., stats_outputs=(mean, rstd))`; generic_op io tensors
`[x, weight?, bias?, out, mean, rstd]`). Section *The ATen entry (aten_group_norm Refinement 2)* below.

Refinement 3 (done): memory_format "contiguous" (torch's NCHW tensor, rank >= 4, tile-aligned) runs a program of
its own, section *NCHW path (aten_group_norm Refinement 3)* below; the channels_last call path is unchanged.

Refinement 4 (done): tile padding (alignment `w_non_aligned` / `h_non_aligned`, both memory formats) and contiguous
ranks 2 / 3. Rank >= 4 NCHW with padding stays on the NCHW program (padded lanes masked, section *NCHW path*,
"Tile padding"); ranks 2 / 3 and channels_last with padding run a third program, section *Lanes path (aten_group_norm
Refinement 4)* below. Dispatch: rank "2" / "3", or channels_last with alignment != tile_aligned -> lanes; contiguous
rank "4+" -> NCHW; channels_last tile_aligned -> the engine.

Refinement 5 (done): float32 on every path. No program changed shape: every x / out / statistics CB is sized from
x's dtype, the readers read face rows of x / weight / bias at `elem_bytes` (a float32 face row is the 64-byte aligned
read itself), and the pivot of a float32 x is not rounded (NCHW: the mean of the group's first face row; d = x - p
rounds once in fp32). The numerical choice is where x enters DEST: the NCHW program's `cb_x` / `cb_x_ring` and the
lanes program's `cb_x` are read only by CopyTile (into the SFPU moment and affine passes), so a float32 x is tagged
`UnpackToDestFp32` (`FP32_X_TO_DEST`, each module): no SrcA, no tf32 truncation, float32-exact results. The engine
already unpacks a float32 input to DEST for its centring (`centre_in_dest`) and takes its exact pivot (section *Exact
pivot of a float32 input*); its statistics and normalize go through the matrix unit (tf32 operands), which the float32
bar allows (relative RMS ~7e-4).

What the ATen layer still needs from the program (op_requirements.md): speed on the SDXL shapes (R6).

## NCHW path (aten_group_norm Refinement 3)

Files: `aten_group_norm_nchw.py` (plan, CB inventory, descriptor, program cache), `kernels/nchw_group_norm_{reader,
compute,writer}.cpp`. One `generic_op`; io tensors `[x, weight?, bias?, out, mean?, rstd?]`.

Why not the engine: in TILE layout a channel of an (N, C, *spatial) tensor is P = prod(spatial[:-2]) * H/32 * W/32
whole tiles of the flat tile order and a group a contiguous run of Tg = C/G * P tiles, so the statistics are
whole-tile sums and the affine a per-channel scalar. The engine's kernels are built around channels-last tile
columns (row broadcasts, spread matrices, groups straddling columns); none of that applies.

Identity (per group, L = Tg * 1024 elements): pivot p, d = x - p, S1 = sum d, S2 = sum d^2, e = S1 / L,
var = max(S2 / L - e^2, 0), rstd = 1 / sqrt(var + eps), mean = p + e, y = (x - p) * a + c with a = rstd * w[c],
c = b[c] - e * a (Refinement 6; it was ((x - p) - e) * rstd * w[c] + b[c]).
p = the mean of the group's first face row (16 elements), rounded to bfloat16: every core of the group reads those
32 bytes and computes the same bits (no pivot rendezvous); x - p is exact in fp32 and a constant group gives d = 0.

### Blocking model

| Axis | Character | Extent knob | Value | Core assignment |
|------|-----------|-------------|-------|-----------------|
| flat tiles (N, C, D, Ht, Wt) | groups are contiguous runs, channels contiguous sub-runs | the core's run | `T / cores` (balanced to one tile) | contiguous runs, row-major over the whole grid; `cores = min(grid, T / MIN_TILES_PER_CORE)` |
| groups (dependent) | one statistic per group | group segments of a run | `<= ceil(run / Tg) + 1` | a group's cores are consecutive; its first core is its root |
| channels (independent) | one (w, b) per channel | channel segments of a run | `<= ceil(run / P) + 1` | follows the run |

Regimes: `resident` (the run fits the L1 budget with the other CBs: x crosses DRAM once; the budget is the free L1
since Refinement 6) and `streamed` (it
does not: the run's first `prefix_tiles` stay resident, `RESIDENT_PREFIX`; the rest streams through a ring of
`STREAM_RING_BATCHES * LOAD_BATCH_TILES` tiles twice). The plan is re-chosen against the L1 that is free when an L1
buffer would collide with the CBs (the engine's quantised budget).

Block schedule (per core):

```
load_run            reader: pivot face rows + weight / bias face rows, then the run (prefix into cb_x, tail into
                    cb_x_ring), LOAD_BATCH_TILES per barrier; the pivots are published behind the first barrier
moments_block       compute, per group segment: one SFPU pass per tile accumulates S1, S2 lane-wise in two fp32
                    DEST tiles; sfpu_reduce (column, row) collapses them to [0][0]; two float32 tiles -> cb_partials
combine             reader: contributor -> root gather slot (16 B + sem_gather); root: float32 solve, (e, rstd) ->
                    contributors (sem_result), (mean, rstd) -> core 0 (sem_stats); coefficient table -> cb_coefs
load_run (pass 2)   streamed only: the tail again, through the ring
normalize_block     compute, per channel segment: CopyTile -> CentredAffine (one SFPU pass) -> PackTile -> cb_out
store_block         writer, STORE_BATCH_TILES per barrier; core 0 then writes the (N, G) mean / rstd tiles
```

Helper use: the normalize is an eltwise chain (CopyTile, PackTile) around a chain element (`CentredAffine`, raw SFPI:
no kernel_lib element applies (x - c0) * c1 * c2 + c3 with runtime scalars in one pass; AddUnary / SubUnary /
MulUnary would be four passes); the moments loop owns its DEST window (SFPU accumulators across a segment's tiles;
the chain keeps DEST across iterations for FPU binaries only) and calls `sfpu_reduce` for the collapse.

Knobs (module constants, single source): `LOAD_BATCH_TILES` 8, `STORE_BATCH_TILES` 8, `OUTPUT_DEPTH_BATCHES` 2,
`STREAM_RING_BATCHES` 8, `RESIDENT_PREFIX` True, `MIN_TILES_PER_CORE` 4, `PIVOT_ELEMS` 16; Refinement 6:
`L1_BUDGET_BYTES` None (the free L1), `WRITE_NOC_POLICY` "fixed", `ABLATE` 0 (perf-only payload stubs); Perf 1:
`WRITE_NOC1_TOP_ROWS` 2 (replaces Refinement 6's `DM_NOC_SPLIT`; `READ_NOC_POLICY` removed), `COEF_WORDS` 2.

Measured (device us, one call, chip 7): UNet 119.1 / 62.0 / 38.2 / 90.4, VAE 96.3 / 370.3 / 737.5 (streamed) /
1658.2 (streamed), every cell under the engine's channels-last baseline (changelog, Refinement 3).

### Tile padding (Refinement 4)

H or W not a multiple of 32: a channel is still `P = D * ceil(H/32) * ceil(W/32)` whole tiles, but the tiles of each
plane's last tile row / column carry padding (garbage; NaN in the goldens). The geometry carries `h_tiles`,
`w_tiles`, `last_rows`, `last_cols` (compile-time); L is the logical `C/G * D * H * W`. Per tile, the compute picks
a padded form only when the tile has padding (`plane_padded` compiles all of it out of aligned planes):
- moments: d = x - p on the valid lanes, 0 elsewhere (selection on the SFPU lane id, never a multiply: NaN * 0 is
  NaN); the FIRST form stores zeros on SFPU rows without data;
- affine: the same chain element (`CentredAffine`, given the flat index of its chain's first tile) stores 0 on
  padded lanes, so out's padding is zero.
SFPU lane geometry (Blackhole, fp32 DEST, checked on device): SFPU row k = 0..31 of a tile covers tile rows
`(k/8)/2*16 + (k%8)/2*4 .. +3` and columns `(k/8)%2*16 + k%2 + 2m`, m = 0..7; the lane id `vConstTileId` is
`16 * (row offset) + 2m`. The pivot is the mean of the valid elements of the group's first face row
(`min(16, W)` when the plane is one tile wide). Measured: (2, 1280, 16, 16) 46.2 us (the aligned (2, 1280, 32, 32),
same tile count, 38.1), (2, 320, 60, 60) 47.4 vs 37.4 aligned (2, 320, 64, 64): the padded SFPU forms walk their 32
SFPU rows with scalar lane bookkeeping (no unroll).

### Refinement 6: SDXL speed (measured breakdown, levers taken)

Breakdown before (stage zones `MaybeDeviceZoneScope`, once per kernel; ablation knob `ABLATE`; (2, 320, 128, 128),
117 us): full 120, reads stubbed 107, writes stubbed 81, both stubbed 64 us. Reads on NoC0 arrive row by row (bottom
grid row done at 15 us, top at 62), writes on NoC1 column by column; the resident regime reads, combines and writes
in sequence on every core. Measured DRAM rates of this chip: ~490 GB/s read-only, ~300 GB/s write-only (both NoCs,
bank-adjacent writers and deeper write windows do not move it: the engine's own history says the same), ~430 GB/s
mixed (a 2R + 1W stream). So a resident cell costs about R / 480 + W / 356 + the combine, and the 2R + 1W streamed
cell sits at the mixed rate.

Levers taken (each measured on device, changelog Refinement 6):
- moments: a tile's 32 SFPU rows summed lane by lane in two SFPU registers and added once into SFPU row 0 of the
  accumulator tiles (FIRST zeroes rows 1..31): 4 SFPU operations a row instead of 8. The collapse is unchanged.
- normalize: `y = (x - p) * a + c`, `a = rstd * w`, `c = b - e * a`, formed once per tile on the SFPU: 2 operations
  a row instead of 4 (the contract's centred form: a constant group gives b exactly).
- solve in float32 (this RISC has no FPU: every float64 operation was a software routine, two of them run-time
  divisions); `1 / L` a compile-time constant, rsqrt in two Newton steps from the bit-trick seed.
- the coefficient table's `[w, b]` half filled behind the loads; semaphore atomics no longer barriered per segment.
- `DM_NOC_SPLIT = "cols"`: the cores of odd grid columns read on NoC1 and write on NoC0 (two reader / writer kernel
  pairs on disjoint core sets): 2-8 % on every NCHW cell. `"rows"`, `"checker"` and the per-tile policies
  (`READ_NOC_POLICY` / `WRITE_NOC_POLICY`: `"spread"` alternate tiles on both NoCs, `"bank"` by the bank's side of
  the chip; dynamic NoC mode) measured slower and stay parked (bit-equal outputs, test_aten_group_norm_r6.py).
- `L1_BUDGET_BYTES = None`: the plan takes the L1 free at call time (~1.375 MiB quantised on an empty Blackhole
  core, against the engine's 1 MiB): (1, 256, 512, 512) bfloat16 becomes resident (1R + 1W), (1, 128, 1024, 1024)
  keeps a 613-tile prefix (was 421). Plans are cached per budget, programs per plan outcome (regime, prefix), and
  every plan-shaping knob is part of the key.
- the writer issues each output tile as soon as it is packed (one barrier and release per batch, as before).

Tried and not kept: one normalize chain over the whole run with the coefficients switched inside the element (exec
runs on all three threads, so per-channel `read_tile_value` pairs up): only 1.3 us faster at a one-tile plane and
the no-DM floor rose from 42.5 to 50.1 us at (2, 320, 128, 128) and from 111 to 137 at (1, 512, 256, 256). A two-wave
read / write overlap: at the measured rates it buys at most ~6 % ((R + W) / 430 against R / 480 + W / 356) before
paying a second combine; not built.

### Perf 1: measured breakdown and what changed

Breakdown at the start (fresh run, ablation knob `ABLATE` with a compute-payload bit 3 added; (2, 320, 128, 128),
104.6 us): no compute 101.1, no compute + no reads (writes only) 67.4, sync only 14.2, reads only 50.3. Reads
(~36-44 us, ~490 GB/s) and writes (~53 us alone, ~395 GB/s) never overlap; compute is overlap-hidden (-3.5 us solo,
~27 us on its own); between the last read and the first write ~6 us of combine on every cell (18 % of
(2, 1280, 32, 32)). Per-core finish times followed grid position: the write phase was not DRAM-bound but STARVED —
~500 GB/s while >= 45 cores write, then a 150-200 GB/s tail of the NoC0 writers in the top grid rows, whose
southbound traffic merges into the DRAM columns behind every core below them. The read phase is zero-sum at
~500 GB/s (DRAM-bound: no read NoC map beat Refinement 6's). Refinement 6's "~300-356 GB/s DRAM write rate" was this
tail, not a DRAM limit.

Changes (each measured; changelog Perf 1):
- NoC map `_core_nocs`: reads keep odd-columns-on-NoC1; the top `WRITE_NOC1_TOP_ROWS` = 2 grid rows write on NoC1,
  every other core on the NoC its reads do not use; a core whose read and write NoC match runs its data-movement
  kernels in dynamic NoC mode (two RISCs never share a dedicated NoC). Focus 106.4 -> 95.9 us.
- normalize: one chain over the run (and one over the streamed tiles) with a cursor element: the math thread reads
  the group's [p, e, rstd] (cb_segs) and the channel's [w, b] (cb_coefs) from L1 when the channel changes; the SFPU
  affine forms a = r * w itself and interleaves 4 rows. 354 -> 158 ns / tile at a one-tile plane.
- combine: x tiles on per-tile NoC transaction ids, pushed as they land; pivots and the [w, b] table behind the first
  batch; the group records themselves go to compute (no per-channel copy); the stats records' barrier after that;
  core 0's reader builds the mean / rstd tiles; the solve's float32 ops on an integer fast path (bit-identical).

After (focus, 95.6 us median): reads 0.5 -> 40.5 (max 43.6), combine 5.2, writes 45.7 -> 77 median, 96.7 last; the
write tail now sits in grid rows 4-6 (NoC0 writers) and the east columns (NoC1 writers): the next lever is a finer
write map (the bake-off's whole-row maps: 1 / 3 / 4 top rows and fractional per-core splits were all slower than 2).
Measured and not kept: bank-coalesced multi-tile reads / writes (6-13 % slower on writes: same-bank runs and bigger
packets both cost), posted / flushed writes (flat), a position-weighted work split (narrow focus win, measured
regressions on (1, 512, 256, 256) and (2, 320, 32, 32), a per-chip table), self-flagged combine records (~0.3 us,
rests on 16-byte NoC write atomicity).

## Lanes path (aten_group_norm Refinement 4)

Files: `aten_group_norm_lanes.py` (plan, CB inventory, descriptor, program cache), `kernels/lanes_group_norm_{reader,
compute,writer}.cpp`. One `generic_op`; io tensors `[x, weight?, bias?, out, mean?, rstd?]`.

Three layouts in which a group or a channel lies INSIDE a tile, so a coefficient changes from one tile row (or
column) to the next. x is viewed as matrices of (R, K) logical elements in TILE layout:

| Mode | Call | Matrices | Rows / columns | Channel | Group | Statistics |
|------|------|----------|----------------|---------|-------|------------|
| ROWS | contiguous rank 3 (N, C, L) | N | C / L | a row | C/G consecutive rows | N * G |
| COLS | channels_last (N, 1, HxW, C), C or HxW not a multiple of 32 | N | HxW / C | a column | C/G consecutive columns | N * G |
| GRID | contiguous rank 2 (N, C) | 1 | N / C | a column | C/G columns of one row | N * G, each of C/G elements |

Why not the NCHW program or the engine: NCHW holds a statistic and an affine coefficient constant over a whole tile;
the engine's channels-last kernels need whole tiles (aligned C and HxW) and read padding as data. Here the
coefficients are per-lane TILES: float32 tables of 32 values (column 0 for a per-row value, broadcast COL; row 0
for a per-column value, broadcast ROW) that the unpacker broadcasts into DEST without loss (`unary_bcast` of a
float32 id tagged `UnpackToDestFp32`: the Blackhole unpack-to-dest broadcast moves hi / lo 16 bits separately).

### Blocking model

| Axis | Character | Extent knob | Value | Core assignment |
|------|-----------|-------------|-------|-----------------|
| units (the core grain) | independent: a unit holds whole statistics | `unit_tiles` | ROWS: `lcm(C/G, 32)/32` tile rows of a sample (capped at the sample) x all tile columns; COLS: a sample; GRID: one tile row of (N, C) | contiguous chunks of units over `min(grid, units)` cores |
| windows (one DEST acquire) | dependent inside a statistic | the window | ROWS: a tile row; COLS: a tile column; GRID: a group | the unit's core |
| tiles of a window | dependent (accumulated lane-wise) | the window's tiles | ROWS: `Kt`; COLS: `Rt`; GRID: the group's tile columns | the unit's core |

Regimes: `resident` (the unit stays in cb_x, every unit takes all of its pages so each starts at the ring's base:
x crosses DRAM once) and, ROWS / COLS only, `streamed` (the unit does not fit `L1_BUDGET_BYTES`: its tiles go
through a ring of `STREAM_RING_BATCHES * LOAD_BATCH_TILES` tiles twice in window order; the group pivots are read
from DRAM, one aligned 64-byte read each). GRID units are one tile row and always resident; a plan that does not fit
raises a ValueError (GRID with ~100+ groups, or the statistics inbox of > ~60 K (sample, group) pairs).

Block schedule (per unit):

```
load_unit         reader: resident, the unit's tiles (LOAD_BATCH_TILES per barrier); streamed, each group's pivot
                  element. Then one float32 pivot table per window (ROWS per row, COLS per column: the pivot of the
                  lane's group = its first element; GRID per sample row: x[n, g * C/G]), the streamed tiles of
                  window w behind its table (pass 1)
moments_block     compute, per window: the pivot table broadcast into D1; per tile d = x - p accumulated in S1, S2
                  (fp32 DEST), padded lanes (and, GRID, lanes outside the group's columns) selected to 0; then the
                  SFPU row sum (ROWS, GRID: per-row sums in column 0) or column sum (COLS: per-column sums in row 0)
solve             ROWS / COLS: the reader sums the window's row / column partials per group in float64, then solves
                  as the NCHW path (e, var clamped at 0, rstd with NaN for var + eps < 0, mean = p + e), sends the
                  unit's 16-byte (mean, rstd) records to core 0, and writes per window the tables mean, a = rstd * w
                  (a float32 product), b. GRID: the SFPU solves every sample lane (e = S1 * (1/L), var, rstd by a
                  bit-trick seed + 3 fp32 Newton steps, NaN / inf cases, mean = p + e); the (mean, rstd) tiles stay
                  in cb_gstats (and go to the writer)
normalize_block   ROWS / COLS: one eltwise chain per window: CopyTile x -> UnaryBcast mean, a, b -> LanesNormalize
                  (x - mean) * a + b, padding 0 -> PackTile. GRID (raw window): per tile, x; per group crossing it,
                  its mean / rstd broadcast COL and (x - mean) * rstd into the output slot on its columns only; then
                  w, b broadcast ROW and y * w + b, padding 0
store_block       writer: the unit's tiles in compute's order (COLS column-major); GRID writes its unit's tile row of
                  the (N, G) mean / rstd tiles; ROWS / COLS: core 0 assembles them from the inbox (the NCHW code)
```

RAW LLK (documented in the compute kernel): the moments window (SFPU accumulators beside a broadcast pivot across a
window's tiles), GRID's normalize window (a variable number of group passes into one output tile), and the SFPI
routines (lane-selected moment update, column-range centring, per-lane normalize / affine with zeroed padding, the
GRID solve); none has a kernel_lib element. Full tiles take unrolled forms without lane bookkeeping.

Knobs: `LOAD_BATCH_TILES` 8, `STORE_BATCH_TILES` 8, `OUTPUT_DEPTH_BATCHES` 2, `TABLE_DEPTH_WINDOWS` 2,
`STREAM_RING_BATCHES` 8, `COEFS_PER_WINDOW` 3.

Measured (device us, one call, chip 7, perf_r4_nonaligned.py): ROWS (1, 6, 3) 13.1, (2, 64, 1000) 61.4 on 4 cores,
(8, 512, 1000) 144 on 110; GRID (1, 3) 5.1, (40, 64) G 16 49.1 on 2 cores, (1024, 512) 91.0 on 32; COLS
(2, 48, 9, 9) 35.0, (2, 320, 20, 20) 258 on 2 cores; streamed (1, 32, 40000) 1320, channels_last (1, 320, 60, 60)
1189 (one unit, one core). The path's parallelism is its unit count (no cross-core combine) and its per-tile cost
~1.5-2 us (three lossless broadcasts per tile, re-initialised per tile by the chain): see changelog, Refinement 4,
for the levers not taken.

---

# Engine design (adopted): gen_group_norm

## Overview

| Field | Value |
|-------|-------|
| Classification | fused compute (cross-core reduction + elementwise normalisation), one device program |
| Goal | Group normalisation of a channels-last `(N, 1, H*W, C)` tensor, drop-in for `ttnn.group_norm` at b5df3ad3989. Every core keeps its slice of the input resident, centres it once against a shared pivot, and one cross-core combine yields the per-group scale and shift. |
| Math | `y[n,0,p,c] = (x[n,0,p,c] - m(n,g)) / sqrt(v(n,g) + eps) * weight[c] + bias[c]`, `g = c // (C/G)`, `m`, `v` = mean and biased centred variance over the group's `C/G` channels at all `H*W` positions of sample `n` |
| References | `eval/golden_tests/gen_group_norm/{feature_spec,helpers,axes}.py`; `.claude/references/{blocking-model,l1-footprint-discipline,ttnn-cb-memory-fundamentals,precision_convention}.md`; `ttnn/cpp/ttnn/kernel_lib/`; `ttnn/ttnn/operations/examples/master.md`; `docs/explorations/gen_group_norm/{advice,lessons}.md`; `l1_ledger.md` (beside this file) |

### How the statistics are computed (the identity every section below realises)

For one sample `n` and one group `g` with `N_g = H*W * C/G` elements:

| Step | Definition | Property |
|------|------------|----------|
| pivot | `p(g)` = mean of `x` over the group's channels at the first `pivot_rows_tiles * 32` positions of the sample | Any value is mathematically legal. It only has to be the **same bits on every core** of the sample's group. |
| centre | `d = x - p(g)` | The only operation on full-magnitude data. `d` has the magnitude of the spread. |
| moments | `e(g) = sum(d) / N_g`, `s(g) = sum(d*d) / N_g` | Plain sums: separable across cores, so one gather suffices. |
| solve | `m = p + e`, `v = max(s - e*e, 0)` | `x - m = d - e`, so `v = E[(d-e)^2] = s - e^2`: the centred variance. |
| affine | `a[c] = weight[c] * rsqrt(v + eps)`, `b[c] = bias[c] - e * a[c]` | `weight` absent: `a = rsqrt(v+eps)`. `bias` absent: `b = -e*a`. |
| normalise | `y = d * a[c] + b[c]` | Two row-broadcast operands per channel column. |

Cancellation in `s - e^2` is bounded by `1 + e^2/v`, `e = m - p`. For data of one distribution `|e| ~ sigma / sqrt(32 * C/G)`; the adversarial bound is `e^2/v <= sample_rows_tiles / pivot_rows_tiles - 1` (the pivot rows are part of the group, so a pivot far from the mean is itself variance). A constant group gives `d = e = s = 0` exactly whenever `32 * pivot_rows_tiles * C/G` is a power of two, and `v` is clamped at 0 before `eps` is added in every other case.

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| num_groups | int | yes | `> 0`, `C % G == 0` | - | CT (group geometry: `group_lanes`, `group_tiles`, spread constants) |
| epsilon | float | no | any float | 1e-12 | CT (fp32 bits) |
| input_mask | ttnn.Tensor | no | native form `[1, G or 2G, 32, 32*block_wt]`, TILE | None | host only: validated, **never read** (derived data) |
| weight / bias | ttnn.Tensor | no | native packed ROW_MAJOR `[1,1,K,32]`, bf16/fp32, same dtype | None | CT flags `has_weight`, `has_bias`; buffer address RT |
| memory_config | ttnn.MemoryConfig | no | interleaved DRAM / L1 (Phase 0) | None = DRAM interleaved | host (output allocation) |
| dtype | ttnn.DataType | no | None or input dtype | None | host only |
| core_grid | ttnn.CoreGrid | no | inside the device grid, valid native split | None | host only: defines `n` for validation, **not** the work split |
| inplace | bool | no | Phase 0: False | True | host only |
| output_layout | ttnn.Layout | no | Phase 0: None or TILE | None | host only |
| num_out_blocks | int | no | Phase 0: None or -1 | None | host only: validated, ignored |
| compute_kernel_config | DeviceComputeKernelConfig / ComputeConfigDescriptor | no | fp32 input needs `fp32_dest_acc_en=True` | `default_compute_kernel_config(dtype, use_welford)` | compute kernel config |
| negative_mask | ttnn.Tensor | no | Phase 0: None | None | host only |
| use_welford | bool | no | Phase 0: False | False | host only (the scheme is already two-moment centred; the later unlock accepts the flag onto the same program) |

Host contract (all before any program is built):

| Item | Decision |
|------|----------|
| Order | `validate()` first: malformed call -> `ValueError`; cell outside SUPPORTED -> `UnsupportedAxisValue`; cell in EXCLUSIONS -> `ExcludedCell`. Result cached per call signature. |
| Registry | `INPUT_TAGGERS` (`num_groups`, `alignment`, `group_alignment`, in this order), `SUPPORTED`, `EXCLUSIONS` inline in `gen_group_norm.py`, axis names exactly those of `feature_spec.TARGET`. Phase 0 SUPPORTED is the list in the op spec (Refinement 8: `num_groups` is a size axis, `SIZE_AXES`: its list is the golden suite's tags and `validate()` accepts every positive divisor of C); EXCLUSIONS = `{dtype: float32, fp32_dest_acc_en: False}`. `affine_dtype` SUPPORTED lists `"none"`. |
| Default config | One exported factory `default_compute_kernel_config(dtype=None, use_welford=False)`: HiFi4, `math_approx_mode=True`, `fp32_dest_acc_en = use_welford or dtype == float32`, `packer_l1_acc=False`, `dst_full_sync_en=False`. No other default anywhere. |
| Channel split `n` | Computed on the host exactly as the native op does (spec "The channel split n") and used only to validate `weight` / `bias` / mask shapes and to refuse an unusable `core_grid`. For an interleaved input `(C/n) % 32 == 0`, so no chunk is padded and stick `j` of the packed weight / bias holds channels `[32j, 32j+32)` for every valid `n`: the reader maps stick `j` to tile column `j`. |
| Plan report (BB-08) | `plan_gen_group_norm(input_tensor, **call)` returns `{regime, grid, cores_per_sample, num_blocks_per_core, block_rows_tiles (nominal), block_width_tiles, gather_tiles_per_col, l1_bytes_per_core, l1_budget_bytes}`. The entry point builds its program from this same object. Inputs placed in L1 do not change the plan (the plan depends on shape, dtypes and grid only), so a production shape gets the same plan wherever the model places its tensors; the one exception (Refinement 15b) is a call whose plan's CBs would reach an allocated L1 buffer: it is planned again against the L1 that is free (see *Streamed two pass*, "The L1 that is free"). |
| L1 bound (BB-05) | `l1_bytes_per_core <= L1_BUDGET_BYTES` (1048576) is the regime predicate. An interleaved shape that fails it for every resident plan takes `streamed_two_pass` (Refinement 15b); a shape that fits neither is refused with `ValueError` carrying the plan. |
| Program cache (BB-07) | The program description is memoised on (padded shape, dtype, affine dtype, has_weight, has_bias, num_groups, epsilon bits, input / output / affine memory configs, resolved compute config, device grid, and the L1 budget the plan was chosen against: `L1_BUDGET_BYTES`, or the quantised free L1 of a call under L1 pressure). Buffer addresses are runtime args patched per call. |
| Zero volume | TARGET item (refinement 7): returns an empty tensor without a program. |
| Structural impossibilities | None beyond `feature_spec.INVALID`. |

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | `(N, 1, H*W, C)`, rank 4, `C % G == 0`; Phase 0: `H*W % 32 == 0`, `C % 32 == 0` |
| Dtype | bfloat16, float32 |
| Layout | TILE (Phase 0) |
| Memory | interleaved, DRAM or L1 (Phase 0) |
| weight / bias | ROW_MAJOR sticks `[1,1,C/32,32]`, bf16 or fp32 (independent of the input dtype), interleaved DRAM or L1 |
| input_mask | TILE, validated only |

### Output

| Property | Value |
|----------|-------|
| Shape | input shape |
| Dtype | input dtype |
| Layout | TILE (Phase 0: `output_layout` None or TILE) |
| Memory | `memory_config`, None = DRAM interleaved (not the input's config) |

## Blocking Model

Tile geometry (alignment-aware, per image): `sample_rows_tiles = ceil(H*W / 32)`, `tensor_cols_tiles = ceil(C / 32)`, tensor tile rows `= N * sample_rows_tiles`. Group geometry: `group_lanes = min(C/G, 32)`, `group_tiles = max(1, (C/G) / 32)`.

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| sample (N) | independent: no statistic spans two samples | `block_samples` | 1: a block never spans samples because the sample is the combine-group boundary; a core that owns several samples walks them as `num_blocks_this_core` blocks | `plan.block_samples` (host constant) | each sample owns `cores_per_sample` consecutive cores (row-major order); when `N > num_cores` each core owns `ceil/floor(N/num_cores)` whole samples | knob-turn |
| positions (H*W tile rows) | dependent: mean and variance span every position; the normalisation itself is elementwise | `block_rows_tiles` | the core's whole assignment: `ceil(sample_rows_tiles / cores_per_sample)` nominal, one block | `plan.block_rows_tiles` -> per-core RT arg (actual), CT arg (nominal) | split across the `cores_per_sample` cores of the sample; combine = gather to the group root + multicast back | knob-turn (the combine exists): HEIGHT_SHARDED is this split pinned by the caller |
| channels (C tile columns) | dependent inside a group, independent across groups | `block_width_tiles` (+ `block_col_start`) | whole width `tensor_cols_tiles`, not split: the row split already fills the grid for every Phase 0 shape with more than one tile row per core, and a column split would re-divide the same bytes | `plan.block_width_tiles`, `plan.block_col_start` -> RT args | not assigned across cores in Phase 0; since Refinement 11 `col_chunks` channel chunks of whole groups, one set of combine groups per chunk, wherever the row split leaves cores idle (`COL_CHUNKS_FILL_GRID`) | knob-turn: channel chunks of whole groups with one combine group per chunk (regime `resident_2d_split`; BLOCK_SHARDED is its physical form) |
| groups inside the per-channel statistics (intermediate) | dependent: a group's `e`, `s` average its `C/G` channel lanes | `group_lanes`, `group_tiles` | from `num_groups` | host (`num_groups`) -> spread constants | root only. Nothing to spread: the data is `2 * block_width_tiles` row tiles | contained change (straddling groups touch only `spread_groups`) |
| cores of a group (intermediate: gathered moments, `[cores_per_sample x C]`) | dependent: summed over cores | `gather_tiles_per_col` | `ceil(cores_per_sample / 32)`: one tile row per core | derived from `plan.cores_per_sample` | the root of the group. The root is a communication role **and** a worker: it owns a block like every other core; only the solve (a few operations on `2 * block_width_tiles` tiles) runs on it alone, and nothing in it is independent across cores | scheme-change (tree combine) |

Every knob above is a parameter threaded from `plan` (single source); the kernels' loops are `for (block_idx = 0; block_idx < num_blocks_this_core; ++block_idx)` with every extent a runtime or compile-time argument. The grid is `device.compute_with_storage_grid_size()` read into the plan, never a literal.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| cb_input_tiles / cb_centred_tiles | none: resident | 1 block | Residency: the input crosses its source tier once and three compute passes re-read L1. |
| cb_input_tiles (fill quantum) | `load_batch_tiles` | `min(nominal_block_tiles, LOAD_BATCH_TILES_MAX = 8)` | Reads issued per barrier. As built (Refinement 3): the block is issued in DRAM bank order (rows outer, columns inner from the core's `stagger_col`) and pushed once; `centre_block` is gated by the pivot rendezvous, not by the first batch. |
| cb_output_tiles | `output_window_tiles = min(nominal_block_tiles, OUTPUT_DEPTH_BATCHES * store_batch_tiles)` | 8 x `min(nominal_block_tiles, STORE_BATCH_TILES_MAX = 2)` (Refinement 3; 2 x 8 before) | The writer issues each store batch as it arrives and leaves the writes in flight; one barrier and one pop per full window. |
| cb_handoff_out, cb_bcast_in | none | one payload (`2 * block_width_tiles`) | Rendezvous slots, one payload live at a time. |
| cb_input_tiles (hand-over quantum, Refinement 7) | `stream_cols = min(block_width_tiles, ceil(STREAM_CHUNK_TILES / block_rows_tiles))`, whole block when not streamed | `STREAM_CHUNK_TILES = 10`, streamed only for a loaded bfloat16 block of a sample of at least `STREAM_MIN_SAMPLE_TILES = 2048` tiles | The reader pushes the block a chunk of whole columns at a time; `centre_block` and `moments_block` run on a chunk while the next ones load (one helper invocation per operation and chunk). Per-column results: no value changes. |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| Aliased `cb_input_tiles` / `cb_centred_tiles` (in-place centring) | capacity must equal `nominal_block_tiles` with one page size, and both pointers must stay in lockstep | capacity is `nominal_block_tiles` exactly; a core with `num_blocks_this_core > 1` owns only full-size blocks (whole samples), a ragged block exists only where `num_blocks_this_core == 1`; `cb_input_tiles` is popped once, after `normalize_block` | The centred tile lands on a different page than the one it was read from: wrong statistics, no error. |
| L1 residency | `block_rows_tiles * block_width_tiles` | regime predicate `l1_bytes_per_core <= L1_BUDGET_BYTES`; refusal on the host otherwise | Launch failure only when the model's own L1 tensors are present. |
| `cb_handoff_out` / `cb_bcast_in` ring | every push and pop is the nominal `2 * block_width_tiles` (the pivot payload fills the first half) | nominal count in `push_back` / `pop_front`, actual count only in the NoC transfer and the compute | Pointer walks past the ring end on the second payload; and the multicast destination address would differ between cores. |
| Multicast destination | one L1 address for every receiver | every CB is allocated on the whole participating core set with identical sizes, in one order, so `cb_bcast_in` and `cb_gather` have the same address on every core | Payload lands in another buffer. |
| Multicast transaction | bytes per `send()` | payload is sent in runs of at most the largest single transaction the pipe issues (`NOC_MAX_BURST_SIZE`, `tt_metal/hw/inc/internal/tt-1xx/*/noc/noc_parameters.h`) unless `mcast_pipe.inl` splits internally: `mcast_send_tiles` parameter | Truncated payload. |
| Gather row slots | `cores_per_sample <= 32 * gather_tiles_per_col` | `gather_tiles_per_col = ceil(cores_per_sample / 32)`; rows `>= cores_per_sample` of the last gather tile are zero-filled by the root before it counts arrivals | Stale L1 enters the sum (NaN-capable, run-to-run different). |
| `store_batch_tiles`, `load_batch_tiles` | none since Refinement 3 (they were divisors of `nominal_block_tiles`) | the reader pushes the block once; the writer wraps its linear read of the output ring by hand, so a ragged last batch is issued as it is | - |
| `BANK_STAGGER` (Refinement 3) | `stagger_col = core index % block_width_tiles` on the interleaved regime, 0 on resident shards | start column of the load issue order and of the `normalize_block` / `store_block` walk | Off: every core is on the same DRAM bank at the same moment (measured 96.8 us against 92.3 us on the flagged case). |
| Streamed block (Refinement 7) | the in-place tail mask addresses the block from the write pointer of `cb_centred_tiles`, which is at the block's first tile only once the whole block is centred | the core that masks a sample's padded tail takes its block as ONE chunk (runtime, `masks_tail`); every other core of the program streams | The mask lands on the next chunk's pages (measured: results no longer bit-identical). |
| Streamed block, `normalize_block` source (Refinement 7) | a chunk's centred tiles are popped from `cb_centred_tiles` after its moments (the reduce reads from the front), so `normalize_block` reads the block through `cb_input_tiles`, the id the pages are still held under | not for a float32 input (`cb_input_tiles` is unpacked straight to DEST there) nor a resident shard (the two ids are different pages): those are one chunk and pop `cb_centred_tiles` after normalize, as before | Compile-time assert. |
| DEST | slots a chain keeps live | every chain uses `<= 3` slots (`DEST_AUTO_LIMIT` is 4 at fp32 half-sync, `dest_helpers.hpp`); `REDUCE_COL` chunking is the helper's | Compile-time assert. |
| Pivot rows | `pivot_rows_tiles <= sample_rows_tiles` | `min(PIVOT_ROWS_TILES, sample_rows_tiles)` | Reads past the sample. |
| DEST-accumulated pack | `PackTile` with `DestAccumulation::PerRow` needs `(PerOuter, PerOuter)` (`eltwise/core/chain.inl:1143-1148`) | as stated | Compile-time assert. |

### Regimes

Named memory boundary for "minimum": the tier the tensor lives in (DRAM, or the other cores' L1 banks for an L1-interleaved tensor). Minimum = the input crosses it once, the output once, weight / bias once.

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| `resident_row_split` | **built** | `memory_layout == INTERLEAVED` and `l1_bytes_per_core(plan) <= L1_BUDGET_BYTES` | `1 sample x block_rows_tiles x block_width_tiles`, resident | Minimum, plus `pivot_rows_tiles * tensor_cols_tiles` input tiles read a second time by each group root, and weight / bias read once per sample group instead of once. Cross-core: one pivot multicast, one row scatter per core, one scale / shift multicast per group. | One block per core means one pivot receive, one gather, one multicast and one set of helper inits per core per call. A smaller block would repeat all of them. |
| `resident_2d_split` | **built as the `col_chunks` knob of `resident_row_split`** (Refinement 8 for L1, Refinement 11 for occupancy: `COL_CHUNKS_FILL_GRID` takes the most chunks that leave every core's tile rows unchanged, so the result is the one-chunk plan's bit for bit; measured faster at every width down to one tile per core, e.g. (1,1,128,512) 24.8 -> 6.8 us at 16 chunks, which retires the Phase 0 estimate that follows). Phase 0 text: deferred: it only raises occupancy where a sample has fewer tile rows than the group has cores and more than one tile column, and no golden INPUTS / LOOSE shape has more than 2 tiles per core in that corner ((4,1,256,64): 2 tiles per core); there the collective cost exceeds the work. Reachable: the block already carries `block_col_start` / `block_width_tiles`, the gather group becomes the cores that share a channel chunk, the solve is unchanged. | `sample_rows_tiles < num_cores // N` and `tensor_cols_tiles >= 2 * group_tiles` | `1 x block_rows_tiles x (chunk of whole groups)` | Same crossings; more, smaller combine groups. | Same as above per chunk. |
| `shard_resident` (HEIGHT_SHARDED, BLOCK_SHARDED) | **built** (Refinement 2, TILE in / TILE out). `cb_input_tiles` (and the root's `cb_pivot_src_tiles`) are ids on the input shard, `cb_centred_tiles` and `cb_output_tiles` ids on the output shard (`ttnn.cb_descriptor_from_sharded_tensor`); `load_block` / `store_block` are credit-only; the block is row-major (the shard's order), so the walks index per-column operands by the inner index and the second moment runs one accumulation per channel column; the combine group is the cores holding one (sample, channel chunk), read off the shard grid in either orientation (`plan["groups"]`). Not built: a shard spanning two samples, and a padded last tile row in a partly filled last shard (both refused with `ValueError`); ROW_MAJOR legs (**built**, Refinement 4): a ROW_MAJOR shard is tilized from where it lies into the tile block (`tilize_block`, the root's pivot rows first) and / or the tile block is untilized into the output shard (`untilize_block`); the tile block is the output shard for a TILE output and one block of the op's own for a ROW_MAJOR output; `inplace` puts the output ids on the input shard; a shard width that is not a multiple of 32 stages its sticks in a zero-padded block (`l1_ledger.md`). | `memory_layout in {HEIGHT_SHARDED, BLOCK_SHARDED}` | the whole shard | Zero NoC traffic for input and output; cross-core as built. | One combine round. |
| `streamed_two_pass` | **built** (Refinement 15b; section *Streamed two pass* below) for groups inside one tile column, whole tile rows and a grid that holds a core per (sample, tile column); any other call that fits no resident plan is still refused on the host. Phase 0 text: needed only when a core's slice cannot stay resident, i.e. above roughly `num_cores * 0.5 MB` of input; the largest golden shape is 16.8 MB (bf16) = 0.13-0.26 MB per core. | `memory_layout == INTERLEAVED` and no resident plan (one chunk, channel chunks, banked split, spread exchange) has `l1_bytes_per_core <= l1_budget_bytes` | one tile column of one sample per core, worked through in sub-blocks of `sub_block_rows_tiles` tile rows (the coarsest that fit beside a ring of `TWO_PASS_RING_CHUNKS` of them) | Input crosses twice (the statistics need every element before any can be normalised, and the slice does not stay). Output once. | Fewer sub-blocks = fewer helper inits, CB handshakes and gather rows. |
| `channel_group_split` (whole groups per core, all rows, no combine) | rejected: superseded by `resident_row_split`. It fills at most `N * tensor_cols_tiles / group_tiles` cores (8 of 64-130 for the flagged case), and a core's slice is `sample_rows_tiles` tiles per column (>= 1 MB there), which cannot stay resident: the input would cross DRAM two or three times. | - | - | Input x2 or x3. | - |
| `dram_three_pass` (mean, variance, normalise each streamed from DRAM) | rejected, dead end: every shape it serves is served by a resident regime with one crossing. | - | - | Input x3. | - |
| `two_round_exact_mean` (gather sums, multicast the mean, gather centred squares, multicast the scale) | rejected: superseded by the pivot identity. Same bytes, one more full gather + multicast rendezvous with every core idle, and a whole-block reduction before centring can start. | - | - | Minimum, 2 combine rounds. | - |
| `local_pivot` (each core centres on its own pivot) | rejected: superseded by the shared pivot. The moments are no longer separable sums, so the root would run several operations on `gather_tiles_per_col * block_width_tiles` tiles per core row on the serial path every core waits on. | - | - | Minimum, 1 round, heavier root. | - |

Regime selection function (pinned): an interleaved input selects `resident_row_split` iff the predicate in its row holds for some channel chunking (Refinement 8: `col_chunks`; a plan that does not fit in one chunk has the channel tile columns cut into equal chunks of whole groups; Refinement 11: a plan that fits in one chunk and leaves cores idle is cut the same way into the most chunks that keep every core's tile rows, each chunk a row split of its own on its own run of cores, `block_width_tiles = tensor_cols_tiles / col_chunks`; the regime, its block operations and its kernels are the same), an interleaved call none of whose resident plans fits selects `streamed_two_pass` where that regime holds (Refinement 15b: `_two_pass_plan`, after every resident candidate), and any other interleaved call that passes validation raises `ValueError` (L1 bound); a HEIGHT_SHARDED / BLOCK_SHARDED input (TILE or ROW_MAJOR) selects `shard_resident` (same L1 predicate, both shards counted). The acceptance and golden tests are pinned to `resident_row_split` by the plan report: a test may assert `plan["regime"]`. Refinement 14 (`shard_resident` only): a shard of several whole samples is `shard_blocks` blocks on its core, each a combine group of one core (a shard that cuts samples is refused, as by the native op); a ROW_MAJOR shard that ends inside a group period takes its block as the one period, cut short; and a shard plan that does not fit L1 falls back, in order, to a window of tile rows for the padded-stick staging block (`SHARD_STAGE_WINDOW`) and to bfloat16 statistic pages for a bfloat16 input under an fp32 DEST (`SHARD_STAT_PAGES_BFLOAT16`), before it is refused (`_shard_plan`). A refusal is `CallRefused`, a `ValueError` and a `RuntimeError`.

### Traffic ranking

| Rank | Candidate split | Source-tier crossings | Cross-core traffic | Verdict |
|------|-----------------|-----------------------|--------------------|---------|
| 1 | positions (dependent) across the grid, block resident, shared pivot | input 1 (+ pivot rows per group), output 1, affine 1 per group | per group: 1 multicast of `block_width_tiles` row tiles, `4 * block_width_tiles` 16-element unicasts per core, 1 multicast of `2 * block_width_tiles` row tiles | **chosen** |
| 2 | positions x channel chunks | same | same bytes in more groups | built: `col_chunks` (Refinements 8 and 11) |
| 3 | positions across the grid, two combine rounds | same | twice the rendezvous | rejected |
| 4 | groups (independent) across cores | input 2-3 (not resident) | none | rejected: more DRAM bytes than rank 1 moves over all tiers |
| 5 | any split, DRAM re-read per pass | input 3 | - | rejected |

The independent-axis split (rank 4) loses on bytes, so "prefer the independent axis" does not apply: the dependent-axis split is chosen as a residency mechanism, and its combine is 3 small transfers per group.

Operand-reuse check for the chosen split (operand vs. position axis): `weight`, `bias` do not vary along positions, so they are reuse-shared: the group root reads them once and they travel folded into the scale / shift multicast; no other core reads them. `input_mask` is not read at all. The pivot is derived once by the root and multicast.

Stall-shadow check: (1) every core waits for the pivot; its block load does not depend on the pivot and runs in that window, and `centre_block` then follows the reader batch by batch. (2) The root waits for the gather; its own block work, its affine reads and its constant tiles fill the window. (3) Every core waits for scale / shift; all remaining work depends on them, so nothing is scheduled there. The reorder in (1) is legal because the pivot identity holds for any pivot, which is what lets the pivot come from one tile row instead of a whole-block mean.

### Block schedule

```cpp
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    publish_pivot_block(block_idx);      // group root only; cross-core: multicast to the group
    load_block(block_idx);
    centre_block(block_idx);
    moments_block(block_idx);
    combine_moments_block(block_idx);    // cross-core: scatter to root, solve_group_stats_block on root, multicast
    normalize_block(block_idx);
    store_block(block_idx);
}
```

| Operation | Block shape | Resident across it | Intended frequency of fixed costs |
|-----------|-------------|--------------------|-----------------------------------|
| `publish_pivot_block` | `pivot_rows_tiles x block_width_tiles` (root's first rows of the sample) | nothing | 1 reduce + 1 spread init, 1 multicast per group per sample |
| `load_block` | `block_rows_tiles x block_width_tiles` | `cb_input_tiles` fills | 1 barrier per `load_batch_tiles` reads, 1 push per block; no init |
| `centre_block` | whole block, column-major walk | pivot rows (`cb_bcast_in`), block | 1 chain init per block; starts behind the first load batch |
| `moments_block` | whole block -> `2 * block_width_tiles` row tiles | centred block | 2 reduce inits + 1 chain init per block |
| `combine_moments_block` | `2 * block_width_tiles` row tiles per core; `gather_tiles_per_col x block_width_tiles x 2` on the root | centred block | per core: 1 write barrier, 1 semaphore increment, 1 atomic barrier. Per group: 1 semaphore wait, 1 multicast |
| `solve_group_stats_block` (inside the combine, root) | `2 * block_width_tiles` row tiles, solved as `2 * solve_tiles` tiles (Refinement 5: packed, see *Packed solve*) | centred block | 1 reduce, 1 spread, 2 chain inits per group per sample |
| `normalize_block` | whole block | scale / shift rows | 1 bcast init + 1 chain init per block |
| `store_block` | whole block, `store_batch_tiles` at a time | - | 1 barrier per output window (`output_window_tiles`) and at the block end |

Since Refinement 7 the loaded block is in **slot order**: slot `s` holds tensor column `(stagger_col + s) % block_width_tiles` (`cb index = s * block_rows_tiles + row`), which is the order it is loaded, handed over and stored in. Walks against per-column operands (pivot, scale, shift, in tensor column order) are two runs of whole columns split at the slot of column 0, and the writer's scatter maps slots to tensor columns. A resident shard has `stagger_col = 0`.

The resident block is stored **column-major** (`cb index = col * block_rows_tiles + row`): the reader chooses the placement, every tile is its own NoC transaction either way, and it makes each per-channel-column walk a contiguous run so that every block operation is one helper invocation over the whole block.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| Grid synchronisation | `cores_per_sample = min(num_cores // N, sample_rows_tiles)` can leave one tile row per core (e.g. 16 tile rows on 16 cores); the three rendezvous then outweigh the block work | Cap `cores_per_sample` so a core owns `>= 4` tile rows |
| Overlap, load vs. centre | `centre_block` follows the reader with cumulative waits; a 8-read batch may be finer or coarser than the DRAM stream wants at 64-130 readers | `load_batch_tiles` 4 / 16 / whole column | Measured (Refinement 3): 8 / 16 / whole block are within 2 % of each other; the lever was the bank order of the issue, not the batch. |
| Overlap, normalise vs. store | Output depth 2 batches | `OUTPUT_DEPTH_BATCHES = 3`, `store_batch_tiles = block_rows_tiles` | Measured (Refinement 3): batch 1 / 2 / 4 / 8 with a 16-tile or whole-block window are within 3 %; 2 x 8 kept (same L1). |
| Root solve on row tiles | The solve runs full-tile operations on tiles whose row 0 is the only valid row, on the path every core waits on | Row-only SFPU vector mode; or compact the `block_width_tiles` rows into one tile before the solve |
| Root solve on row tiles: TAKEN (Refinement 5) for bfloat16 statistics | 22 us of the flagged case's 92.9 us were this chain (measured) | Rows compacted into one tile by matmul against 0 / 1 selectors: 73.6 us. float32 statistics still run the chain on row tiles: the compaction matmul takes them as SrcA (lossy); row-only SFPU vector mode or a dataflow row copy would cover them |
| Overlap, load vs. centre and moments: TAKEN (Refinement 7) | 8.3 us of centre + moment walks ran after the 20.7 us load of the slowest cores of the flagged case (measured) | Chunked hand-over (`STREAM_CHUNK_TILES`): 73.2 -> 68.9 us. 6 / 10 tiles equal, 20 tiles 70.4, one column 69.6, whole block 73.0. |
| DRAM traffic on both NoCs | Reads on NoC 0 and writes on NoC 1 leave the other NoC without DRAM traffic in each phase | Alternating the reads / writes of a kernel over both NoCs (dynamic NoC mode): measured 71.1 us against 73.2 (noise band) with a local bypass of the kernel_lib multicast's `static_assert(noc_mode != DM_DYNAMIC_NOC)`; not shippable, removed. A path-aware choice (the NoC with the shorter way to each bank) was not tried. |
| Group placement | The root and the cores with the remainder rows sit on the first grid rows, which a full-grid DRAM load serves last | `GROUP_PLACEMENT_REVERSED` (a plan knob, bit-identical results): measured 71.0 us against 68.6, off. |
| Multicast wire format | Whole row tiles are sent (31/32 of the payload is unused) | Stage the valid rows and send `2 * block_width_tiles * 32` elements |
| Gather wire format | `4 * block_width_tiles` 16-element unicasts per core | One staged compact write per core plus a root-side scatter |
| First moment datapath | `reduce` with the `ReduceTile` path (one matmul-reduce per tile) | Pairwise add accumulation at `block_rows_tiles >= 8`; one walk that accumulates both moments |
| Shift add | `DestReuseBinary` on pre-broadcast full tiles | SFPU add from a second DEST slot |
| Affine read | One read of weight / bias per sample group | One injector for all groups |
| Pivot quality | `PIVOT_ROWS_TILES = 1` (lowest latency) | 2-4 tile rows where 16-bit DEST precision matters |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| Pivot rows -> root | input tiles | reader, `TensorAccessor`, into `cb_pivot_src_tiles` | First read the root issues: it gates every core's `centre_block`. |
| Pivot -> group | stat row tiles (row 0 valid, lane = channel, group-constant) | root compute -> `cb_handoff_out` -> root writer `McastArgs::sender().send()` -> every group core's `cb_bcast_in` (the root included: degenerate local copy) | Receivers' writer: `receiver().receive()`, then `push_back(2 * block_width_tiles)`. |
| Input -> core | input tiles, column-major in `cb_input_tiles` | reader, one `noc_async_read` per tile, issued in DRAM bank order (rows outer, columns inner from `stagger_col`), barrier per `load_batch_tiles`, one `push_back` per block | Works unchanged for DRAM and L1 interleaved. |
| Centre | input tiles in place | compute, `cb_input_tiles` -> `cb_centred_tiles` (aliased allocation) | See Mechanism caps. |
| Moments -> root | 16-element face rows | every core's writer: for each of the `2 * block_width_tiles` row tiles, 2 unicast writes of row 0 into row `core_index_in_group % 32` of the root's `cb_gather` tile `(stat, core_index_in_group / 32, col)`; write barrier; `noc_semaphore_inc` on the root; atomic barrier | The root deposits its own rows the same way. Row `r` of a tile: elements `[16r, 16r+16)` of face 0 and of face 1 for `r < 16`, of faces 2 and 3 (`r - 16`) otherwise; face `f` starts at element `256 f` (layout: `ttnn/cpp/ttnn/kernel_lib/tile_column_dataflow.hpp:11-14`). |
| Gather -> root compute | stat tiles, `[stat][gather tile row][col]` | root writer: `reserve_back`, zero the unused rows (`l1_helpers.hpp`), `noc_semaphore_wait(cores_per_sample)`, reset, `push_back` | |
| Affine -> root | weight / bias sticks as rows of the solve tiles in `cb_affine_rows` | root reader: stick `j` -> row `j % solve_rows_per_tile` of tile `j / solve_rows_per_tile` (two 16-element halves; row 0 of tile `j` when the solve is not packed) | Absent operand: nothing read, nominal push. |
| Scale / shift -> group | stat row tiles, `[scale x block_width_tiles][shift x block_width_tiles]` | root compute -> `cb_handoff_out` -> multicast -> `cb_bcast_in` | Second use of the same channel. |
| Output -> destination | output tiles, column-major from `stagger_col` | writer, one `noc_async_write` per tile, issued per `store_batch_tiles`, barrier and `pop_front` per `output_window_tiles` | |

Every kernel ends with its barriers taken (read, write, atomic): BB-03.

TARGET axes as realisations of this scheme:

| TARGET value | Cut | Class | What changes |
|--------------|-----|-------|--------------|
| `memory_layout = HEIGHT_SHARDED` | positions (dependent), pinned by the caller | knob-turn: the combine exists | Regime `shard_resident`: CB backing and credit-only load / store; one block = the shard. |
| `memory_layout = BLOCK_SHARDED`, either `orientation` | positions x channel chunks | knob-turn on the assignment | `resident_2d_split` geometry read off the shard grid; one combine group per (sample, channel chunk). |
| `layout` / `output_layout = ROW_MAJOR` (sharded) | - | new phases, same scheme | `tilize` after load, `untilize` before store, inside the kernels. |
| `inplace = True` | - | placement | `cb_centred_tiles` over the input shard. |
| `alignment = hw_non_aligned` | - | knob-turn | True `H*W` in the spread constant, last-tile-row mask in `moments_block`. |
| `alignment = c_non_aligned` | - | contained | Padded lanes masked in the spread constant; weight / bias packing follows `n`. Interleaved input (Refinement 13): groups that divide a tile need nothing (the padding lanes are groups of their own); any other group size makes the whole width one group period (`group_period_tiles = tensor_cols_tiles`, `num_groups <= 32`), whose membership tiles stop at channel C (`spread_channels`), and `n = 1`. |
| `group_alignment = straddling_groups` | - | contained | Only `spread_groups` on the root changes; workers are group-agnostic. |
| `use_welford = True`, `num_out_blocks = explicit`, `negative_mask = given` | - | host | Accepted onto the same program / validated and not read. |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | a block: `(sample, block_rows_tiles consecutive tile rows, block_width_tiles tile columns)` |
| Grid | `device.compute_with_storage_grid_size()`; participating cores = the first `num_groups_of_cores * cores_per_sample` cores in row-major order (`ttnn.grid_to_cores(..., row_wise=True)`) |
| Per-core work, `N <= num_cores` | `cores_per_sample = min(num_cores // N, sample_rows_tiles)`; sample `n` owns cores `[n * cores_per_sample, (n+1) * cores_per_sample)`, the first is its root; rows: `base = sample_rows_tiles // cores_per_sample`, the first `sample_rows_tiles % cores_per_sample` cores own `base + 1`; `num_blocks_this_core = 1` |
| Per-core work, `N > num_cores` | `ttnn.split_work_to_cores(grid, N)`: each core owns whole samples, `block_rows_tiles = sample_rows_tiles`, group size 1 (the core is its own root), `num_blocks_this_core` = its sample count |
| Remainder | Ragged rows only where `num_blocks_this_core == 1`; such a core pushes the nominal counts on rendezvous CBs and its actual tile counts on `cb_input_tiles` / `cb_centred_tiles` / `cb_output_tiles` |
| Multicast | `ttnn.Mcast(device, ttnn.McastConfig(noc=<writer NoC>), participating_cores, cores_per_sample, ttnn.McastFixedSenderConfig(sender_index=0))`, attached to the writer kernel(s) |
| Gather semaphore | one `ttnn.SemaphoreDescriptor` on the participating cores, id = `mcast.next_semaphore_id()` |
| Kernel variants | Root cores and worker cores are disjoint core ranges of the same three sources with a compile-time `is_root`, so a worker image carries no solve and no affine code (BB-04) |

## Circular Buffers

`T_in`, `T_out`, `T_stat`, `T_aff` = tile bytes of the input dtype, output dtype, stat format (`Float32` iff `fp32_dest_acc_en`, else `Float16_b`) and affine dtype. `Wb = block_width_tiles`.

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| cb_input_tiles | 0 | `T_in` | `nominal_block_tiles = block_rows_tiles * Wb` | spans positions and channels of the block; resident under the regime predicate | input dtype | reader | compute | load -> end of block (popped once, after normalize) |
| cb_centred_tiles | 1 | `T_in` | same allocation as cb_input_tiles (alias) | same bytes, second credit counter | input dtype | compute | compute | centre -> normalize |
| cb_output_tiles | 2 | `T_out` | `output_window_tiles` | streams over the block | output dtype | compute | writer | normalize / store |
| cb_pivot_src_tiles | 3 | `T_in` | `pivot_rows_tiles * Wb` | spans channels, constant in positions | input dtype | reader | compute | publish_pivot (root) |
| cb_affine_rows | 4 | `T_aff` | `2 * Wb` (weight rows, bias rows) | spans channels | affine dtype (input dtype when no affine) | reader | compute | start -> solve (root) |
| cb_scaler | 5 | bf16 tile | 1 | constant: SUM scaler 1.0 | Float16_b | writer (root) / reader (worker), see Refinement 9 | compute | whole kernel |
| cb_group_spread | 6 | `T_stat` | 2 (pivot matrix, stats matrix) | constant | stat format | reader | compute | whole kernel (root) |
| cb_handoff_out | 7 | `T_stat` | `2 * Wb` | spans channels; one payload at a time | stat format | compute | writer | pivot, moments, scale / shift hand-offs |
| cb_bcast_in | 8 | `T_stat` | `2 * Wb` | spans channels; one payload at a time | stat format | writer | compute | pivot (centre), scale / shift (normalize) |
| cb_gather | 9 | `T_stat` | `2 * gather_tiles_per_col * Wb` | spans channels and the cores of the group | stat format | writer | compute | combine (root) |
| cb_work_a | 10 | `T_stat` | `2 * Wb` | sequential-helper intermediate, full block of row tiles | stat format | compute | compute | within publish_pivot, moments, solve |
| cb_work_b | 11 | `T_stat` | `2 * Wb` | sequential-helper intermediate; holds the broadcast shift tiles during normalize | stat format | compute | compute | within solve, normalize |

All twelve are allocated on every participating core (address identity for the multicast and the gather). `cb_input_tiles` and `cb_centred_tiles` are one `CBDescriptor` with two `CBFormatDescriptor`s.

CB sync (pushes = waits, per block):

| CB | Producer pushes | Consumer waits / pops |
|----|-----------------|-----------------------|
| cb_input_tiles | block tiles, one push | cumulative waits in centre, one pop of the block after normalize |
| cb_centred_tiles | 1 per tile (centre) | upfront wait, no pop (moments); 1 per tile wait + pop (normalize) |
| cb_output_tiles | 1 per tile | cumulative wait per `store_batch_tiles`, one pop per `output_window_tiles` |
| cb_pivot_src_tiles, cb_affine_rows, cb_group_spread | nominal page count once per block (root) | consumed by the root's helpers, popped after use |
| cb_scaler | 1, once | never popped by `reduce`; popped once at kernel end |
| cb_handoff_out | `2 * Wb` per payload (root 3 payloads, worker 1) | `2 * Wb` per payload |
| cb_bcast_in | `2 * Wb` per payload (2 payloads) | popped `2 * Wb` after centre and after normalize |
| cb_gather | `2 * gather_tiles_per_col * Wb` once (root) | `reduce` bulk wait / pop |
| cb_work_a / cb_work_b | per step | fully drained by the next step |

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `publish_pivot_block` (root) | `pivot_rows_tiles x Wb` | `reduce<SUM, REDUCE_COL>` -> `spread_groups` (pivot matrix) | cb_pivot_src_tiles (`pivot_rows_tiles * Wb`, popped) | cb_handoff_out (`Wb` valid, pushed as `2 * Wb`) | writer multicasts `Wb` tiles; every group core's cb_bcast_in holds the pivot rows |
| 2 | `load_block` | block | raw dataflow | source tensor | cb_input_tiles (block) | filled, column-major |
| 3 | `centre_block` | `grid(Wb, block_rows_tiles)` | `sub` with row broadcast, column-indexed pivot operand | cb_input_tiles (cumulative wait, not popped); cb_bcast_in (`Wb`, upfront wait) | cb_centred_tiles (1 per tile, same pages) | cb_centred_tiles holds the block; cb_bcast_in popped (`2 * Wb`); cb_input_tiles still holds its credit |
| 4a | `moments_block`, first moment | `ReduceInputBlockShape::of(block_rows_tiles, 1, Wb)` | `reduce<SUM, REDUCE_COL>`, `WaitUpfrontNoPop` | cb_centred_tiles (block, not popped), cb_scaler | cb_handoff_out (`Wb`: per-channel `sum(d)`, row 0) | - |
| 4b | `moments_block`, second moment | `grid(Wb, block_rows_tiles)` then `of(1, Wb)` | `eltwise_chain` (`BinaryFpu` Mul of the tile with itself, `DestAccumulation::PerRow`) -> `reduce<SUM, REDUCE_COL>` | cb_centred_tiles (caller-managed, not popped); cb_work_a (`Wb`) | cb_work_a (`Wb`); cb_handoff_out (`Wb`: per-channel `sum(d*d)`) | cb_handoff_out holds `2 * Wb` |
| 5a | `combine_moments_block`, scatter | `2 * Wb` row tiles | raw dataflow | cb_handoff_out (`2 * Wb`, popped) | root's cb_gather (remote) | root's cb_gather pushed once all `cores_per_sample` arrivals are counted |
| 5b | `solve_group_stats_block` (root) | `of(gather_tiles_per_col, Wb, 2)` then `2 * Wb` row tiles | `reduce<SUM, REDUCE_COL>` -> `spread_groups` (stats matrix) -> `eltwise_chain` x2 | cb_gather; cb_work_a / cb_work_b; cb_affine_rows; cb_group_spread | cb_handoff_out (`[scale x Wb][shift x Wb]`) | root-only CBs popped; writer multicasts; every group core's cb_bcast_in holds scale / shift |
| 6 | `normalize_block` | `Wb` then `grid(Wb, block_rows_tiles)` | `unary_bcast<Row>` (shift rows -> full tiles) -> `eltwise_chain` (`BinaryFpu` Mul row broadcast, `DestReuseBinary` Add, `PackTile`) | cb_bcast_in (`2 * Wb`); cb_work_b (`Wb`); cb_centred_tiles (1 per tile, popped) | cb_work_b (`Wb`); cb_output_tiles (1 per tile) | cb_bcast_in, cb_work_b popped; cb_input_tiles popped (block): the allocation is free for the next block |
| 7 | `store_block` | block | raw dataflow | cb_output_tiles (`store_batch_tiles` per step) | destination tensor | - |

Refinement 1 additions to this table (same program, no new cross-core step):

| Block operation | Block shape | Realization | CBs |
|-----------------|-------------|-------------|-----|
| `centre_block`, tail mask (only the core owning a sample's last tile row, only when `H*W % 32 != 0`) | the `Wb` tail tiles of the column-major block (`StridedTileRange{R - 1, R}`) | `eltwise_chain`: `BinaryFpu` Mul with the 0/1 row mask, packed in place (caller-managed, `TileAddressing::Strided`), then one empty revolution of `cb_work_a` as the packer -> unpacker edge | cb_centred_tiles (in place), cb_tail_mask (1 tile, reader-built) |
| `publish_pivot_block`, padded pivot rows (root, only when the pivot rows reach the padded tile row) | `Wb` tiles | reader zeroes rows `[H*W % 32, 32)` of those tiles over the NoC before the push; pivot constant uses `min(32 * pivot_rows_tiles, H*W)` positions | cb_pivot_src_tiles |
| `spread_groups`, straddling groups | periods of `P = lcm(C/G, 32) / 32` row tiles | `matmul_block` `[1 x P] x [P x 1]` membership tiles -> one group-space tile per period; `MulUnary` by `k`; `matmul_block<transpose>` `[1] x [1 x P]` back to lanes | cb_group_spread holds the `P` membership tiles; work rings as before |

The core that masks the tail must hold a full nominal block (its `cb_centred_tiles` write pointer is then at the ring base for the in-place pack): with a padded tail the plan gives the remainder rows to the last cores of the group instead of the first.

`spread_groups(X, M)` on `Wb` row tiles: per group, `sum of its group_tiles tiles` (only when `group_tiles > 1`), one tile matmul `X_row x M`, result replicated to the group's `group_tiles` columns. `M[c', c] = k` where lanes `c'`, `c` lie in the same `group_lanes`-wide segment, else 0; `k = 1 / (32 * pivot_rows_tiles * C/G)` for the pivot matrix and `1 / (H*W * C/G)` for the stats matrix (bit patterns packed on the host in the stat format). The stats matrix therefore turns the raw gathered sums directly into `e` and `s`.

Solve chains on the root (order is the contract; fusion is the implementer's): `v = relu(s - e*e)`; `scale = rsqrt(v + eps)` (`* weight row` when present); `shift = -(e * scale)` (`+ bias row` when present). `rsqrt` follows `math_approx_mode`. `e*e`, `s - e*e` and `e*scale` are on small quantities; no difference of two large numbers passes through an FPU operand anywhere in the program.

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| all compute | boot | `compute_kernel_hw_startup` | `tt_metal/hw/inc/api/compute/compute_kernel_hw_startup.h:59` | once, first statement, `SrcOrder::Regular` | - | - | - |
| publish_pivot, moments 4a/4b, solve | helper | `compute_kernel_lib::reduce` | `ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp:654-681` (policies `:121`, shape `:300-311`) | `<PoolType::SUM, ReduceDim::REDUCE_COL, in, cb_scaler, out, policy>`; 4a: `ReduceInputPolicy::WaitUpfrontNoPop` | per row above | per row above | `ReduceInputBlockShape::of(rows, cols, batches)` = `(pivot_rows_tiles, Wb)`, `(block_rows_tiles, 1, Wb)`, `(1, Wb)`, `(gather_tiles_per_col, Wb, 2)` |
| scaler | helper | `dataflow_kernel_lib::calculate_and_prepare_reduce_scaler` | `ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp:116` | `<cb_scaler, PoolType::SUM, ReduceDim::REDUCE_COL>` | - | cb_scaler | - |
| centre_block | helper | `compute_kernel_lib::sub` | `ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp:54-61` | A `input(cb_input_tiles, WaitPolicy::Cumulative, PopPolicy::None, InputTileMapping::Block)`; B `input(cb_bcast_in, BroadcastDim::Row, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Col)`; `output(cb_centred_tiles)` (`chain.hpp:233`, `:257-262`, `:330-335`; legal pair `chain.inl:35`) | cb_input_tiles, cb_bcast_in | cb_centred_tiles | `IterationShape::grid(Wb, block_rows_tiles)` (`chain.hpp:146-173`) |
| moments 4b | helper | `compute_kernel_lib::eltwise_chain` | `ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp:619-620` | `BinaryFpu<BinaryFpuOp::Mul, input(cb_centred_tiles, None, None, Block), input(cb_centred_tiles, None, None, Block), Dst::D0, DestAccumulation::PerRow>` (`:562-573`, `:308-312`), `PackTile<output(cb_work_a, ReservePolicy::PerOuter, PushPolicy::PerOuter, ..., DestAccumulation::PerRow)>` (`:587-591`) | cb_centred_tiles | cb_work_a | `grid(Wb, block_rows_tiles)` |
| spread_groups, sum step | helper | `compute_kernel_lib::reduce` with `ReduceAlgorithm::AccumulateViaAdd`, `ReduceWithinTile::Skip` | `reduce_helpers_compute.hpp:165`, `:200-242` | `of(1, group_tiles, Wb / group_tiles)` | cb_work_a / cb_work_b | the other work CB | `group_tiles` |
| spread_groups, matmul step | helper | `compute_kernel_lib::matmul_block` | `ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp:358` | `MatmulBlockShape::of(1, 1, 1, 1, 1, 1, batch)`, in1 = cb_group_spread retained (`InputPolicy::NoWaitNoPop`), `InitMode::Short`, `DataFormatReconfig::INPUT_AND_OUTPUT` | work CB, cb_group_spread | work CB / cb_handoff_out | `batch = Wb / group_tiles` |
| spread_groups, replicate step | helper | `compute_kernel_lib::copy` | `convenience.hpp:112-113` | `grid(Wb / group_tiles, group_tiles)`, `InputTileMapping::Col` | work CB | work CB / cb_handoff_out | `group_tiles` |
| solve chains | helper | `eltwise_chain` with `BinaryFpu`, `CopyTile` (`chain.hpp:553-557`), `Square` (`eltwise/unary/misc.hpp:33`), `SubBinary` / `MulBinary` (`eltwise/binary/sfpu/basic.hpp:26,28`), `Relu` (`eltwise/unary/activations.hpp:22`), `AddUnary` (`eltwise/unary/scalar.hpp:26`), `Rsqrt<Approx>` (`eltwise/unary/math.hpp:38`), `Negative` (`eltwise/unary/misc.hpp:22`), `PackTile` | as cited | `IterationShape::tiles(Wb)`; operands of one chain may sit at an offset in a work CB (`TileAddressing::Offset`, `chain.hpp:286`) | cb_work_a/b, cb_affine_rows | cb_handoff_out | `Wb` |
| normalize, shift tiles | helper | `compute_kernel_lib::unary_bcast` | `ttnn/cpp/ttnn/kernel_lib/eltwise/broadcast/bcast.hpp:33-34` | `<BroadcastDim::Row, input(cb_bcast_in, None, None, Block, Enabled, TileAddressing::Offset), output(cb_work_b)>`, base `Wb` | cb_bcast_in | cb_work_b | `Wb` |
| normalize_block | helper | `eltwise_chain` | `chain.hpp:619-620` | `BinaryFpu<Mul, input(cb_centred_tiles), input(cb_bcast_in, BroadcastDim::Row, None, None, InputTileMapping::Col)>`, `DestReuseBinary<BinaryFpuOp::Add, input(cb_work_b, None, None, InputTileMapping::Col), DestReuseType::DEST_TO_SRCA>` (`:579-583`), `PackTile<output(cb_output_tiles)>` | cb_centred_tiles, cb_bcast_in, cb_work_b | cb_output_tiles | `grid(Wb, block_rows_tiles)` |
| multicast (pivot, scale / shift) | helper | `dataflow_kernel_lib::McastArgs`, `sender(noc).send(src, dst, bytes)`, `receiver(noc).receive()`; host `ttnn.Mcast` + `attach()` | `ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp:310` (usage `:35-47`), `mcast/kernel/pipes/mcast_pipe.hpp:92`, `mcast/host/mcast.hpp:131` | group size `cores_per_sample`, fixed sender 0 | cb_handoff_out (root) | cb_bcast_in (group) | `cores_per_sample`, `mcast_send_tiles` |
| load_block, pivot rows, affine rows | raw_api | `TensorAccessor` + `noc_async_read` + barrier | `tech_reports/tensor_accessor/tensor_accessor.md`; `tt_metal/hw/inc/api/dataflow/dataflow_api.h:501` | page id `= (first_tile_row + row) * tensor_cols_tiles + block_col_start + col` | tensor | cb_input_tiles, cb_pivot_src_tiles, cb_affine_rows | `load_batch_tiles` |
| store_block | raw_api | `TensorAccessor` + `noc_async_write` + barrier | `dataflow_api.h:824` | same page id map | cb_output_tiles | tensor | `store_batch_tiles` |
| gather scatter + count | raw_api | `noc_async_write`, `noc_async_write_barrier`, `noc_semaphore_inc`, `noc_async_atomic_barrier`, `noc_semaphore_wait`, `noc_semaphore_set` | `dataflow_api.h:824`, `:2437`, `:2034`, `:2114`, `:2172` | root virtual coords (`device.worker_core_from_logical_core`) as RT args | cb_handoff_out | root cb_gather | `gather_tiles_per_col` |
| spread matrix fill | raw_api | reader writes the tile in L1 | - | host-packed constant bits, `group_lanes` | - | cb_group_spread | - |

Helpers considered and rejected for the `raw_api` rows:

| Row | Candidate | Mismatch (file:line) | Reason |
|-----|-----------|----------------------|--------|
| load / store | none exists for interleaved tile streaming in `kernel_lib` | `tilize_helpers_dataflow.hpp`, `tile_column_dataflow.hpp` are stick / column specific | Plain page streaming is the documented raw pattern (`ttnn-cb-memory-fundamentals.md`, TensorAccessor Pattern). |
| gather scatter | `McastArgs` | `mcast_args.hpp:19`: one sender to a receiver group | The gather is many-to-one with a distinct destination row per source. |
| gather scatter | `ccl_helpers_dataflow.hpp` | `:299-301`: fabric routes between chips | Cross-chip transport, not on-chip unicast. |
| spread matrix fill | `prepare_reduce_scaler` | `reduce_helpers_dataflow.hpp:48`: fills the row-0 scaler layout only, and the header restricts it to reduce scalers (`:27`) | A block-diagonal 32x32 constant is not a reduce scaler. |
| affine rows | `tilize` | needs 32 sticks per tile row (`ttnn-cb-memory-fundamentals.md`, Tilize Data Flow Pattern) and a compute pass | One stick is one row; the reader places its two 16-element halves directly. |

## Broadcast Verification

| Phase | Op | CB_A (semantic name) Valid Region | CB_B (semantic name) Valid Region | Broadcast Dim |
|-------|-----|-----------------------------------|-----------------------------------|---------------|
| centre_block | sub | cb_input_tiles: All | cb_bcast_in (pivot): Row0 | Row |
| moments 4b | mul (acc) | cb_centred_tiles: All | cb_centred_tiles: All | None |
| spread_groups | matmul | work CB: Row0 | cb_group_spread: All | - (row vector x matrix -> Row0) |
| solve chains | mul / sub / add | work CB: Row0 | work CB / cb_affine_rows: Row0 | None (row 0 against row 0; other rows are don't-care) |
| normalize, shift tiles | unary bcast | cb_bcast_in (shift): Row0 | - | Row -> All |
| normalize_block | mul | cb_centred_tiles: All | cb_bcast_in (scale): Row0 | Row |
| normalize_block | add (dest reuse) | DEST: All | cb_work_b (shift): All | None |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Aliased in-place centring | The reader still pushes into `cb_input_tiles` while `centre_block` packs; one CB id would give that buffer two producers | Two ids on one allocation; `centre_block` never pops `cb_input_tiles` (cumulative wait), compute pops it once after `normalize_block`, which is also what stops the reader from loading the next block over live data |
| Credit-free passes | `moments_block` 4b reads `cb_centred_tiles` with caller-managed policies; without a real wait it could run ahead of `centre_block`'s packer | 4a runs first with an upfront wait on the whole block, so the edge exists before 4b; `normalize_block` waits per tile |
| Matmul boot order | `matmul_block_helpers.hpp:100-104` asks for a `SrcOrder::Reverse` boot, every other helper here for `Regular` | Both matmul operands (row tile, spread matrix) have the stat format and the 32x32 shape, so the boot mapping is symmetric; the helper's `InitMode::Short` + `INPUT_AND_OUTPUT` reconfig reprograms both sources per call. The sub-tile-group acceptance case exercises it first. If the helper cannot run under a `Regular` boot, the spread step is built on raw `matmul_tiles` with the same contract |
| Tile face layout in the gather | A core's row is written as two 16-element face rows at computed offsets | Offsets stated in Dataflow Strategy; a wrong offset fails every case with more than one core per sample, so the two-core case is the first probe |
| Unused gather rows | `cores_per_sample % 32 != 0` leaves rows no core writes | Root zero-fills exactly those rows (disjoint from every sender's row, so no race) before counting arrivals |
| Hand-over before data landed (BB-06) | Semaphore increment racing the row writes | Write barrier before the increment; the root pushes `cb_gather` only after the count is reached |
| Negative variance | `s - e*e` can round below zero for a constant group | `relu` before `+ eps` |
| 16-bit DEST | Moments accumulate with 8 mantissa bits; the adversarial pivot bound is not covered at that width | Statistics CBs follow the DEST width (no wide page under 16-bit DEST); the accuracy claim at 16-bit DEST is the golden tolerance for one-distribution data; `PIVOT_ROWS_TILES` is the knob |
| fp32 through the FPU | Operands are taken at 19 mantissa bits | Only `x - pivot` handles full-magnitude data; `helpers.TOLERANCES[float32]` (0.02) is the declared budget for it |
| Root-only CBs on every core | Address identity costs L1 on workers | Counted in the predicate; see `l1_ledger.md` |
| Kernel image size (BB-04) | The root path adds reduce, matmul and SFPU code to the compute image | `is_root` compile-time variants on disjoint core ranges |
| `core_grid` / `num_out_blocks` | They define the native packing, not this op's split | Validated and otherwise ignored; results are identical for every valid grid by construction |

## Packed solve (Refinement 5)

`solve_group_stats_block` works on per-channel-column row tiles (row 0 valid) and is SFPU work on whole tiles
(about 9 operations per tile). When the plan sets `solve_packed` (bfloat16 statistics and
`block_width_tiles >= SOLVE_PACK_MIN_COLS`) the root solves `solve_tiles = ceil(block_width_tiles / 32)` tiles
per statistic instead of `block_width_tiles`:

| Step | Operation | Helper | From -> to |
|------|-----------|--------|-----------|
| `pack_stat_rows` | tile `p` = sum over its columns `j` of `selector(r = j % 32, 0) x row tile j` | `matmul_block`, K = columns of the tile, selectors as the held left operand (`WaitAndRetainOnLastBlock`) | row tiles -> `cb_work_a` (via `cb_work_b`) |
| group spread | unchanged `spread_groups`; for groups inside one tile column it runs AFTER the pack (it acts on lanes, so one matmul per solve tile), for wider or straddling groups BEFORE it (it mixes columns) | `matmul_block` / `reduce` | work rings |
| solve | the Phase 0 chain over `solve_tiles` tiles; weight / bias are rows of `cb_affine_rows` tiles | `eltwise_chain` | `cb_work_a` -> `cb_work_b` |
| `unpack_stat_rows` | row tile `j` = `selector^T(0, r) x tile p` | `matmul_block`, `solve_rows_per_tile` output tiles per call | `cb_work_b` -> `cb_handoff_out` |

Knobs (plan, single source `solve_packing()`): `SOLVE_PACK_MIN_COLS` (2), `solve_tiles`, `solve_rows_per_tile`,
`row_select_tiles`. Rows of a solve tile that no column lands on are zero through the pack and are never
selected by the unpack. Results are bit-identical to the row-tile solve for bfloat16 statistics (the matmul
operand register holds a bfloat16 mantissa exactly); float32 statistics are not packed.

## Fixed work of small configurations (Refinement 9)

Three changes, none of them to the arithmetic (outputs bit-identical, measured). They matter where the op is not bound by the engine or the DRAM: one tile, one tile row, more samples than cores, float32 statistics.

- **Solo combine** (`SOLO_COMBINE`, `plan["solo_group"]`, compile-time `solo_group`). A combine group of one core is its own root: the compute kernel packs the pivot and the scale / shift rows straight into `cb_bcast_in` and reads its own moment rows from `cb_handoff_out` (copied into tensor column order, two runs per statistic around the stagger column, where the gather reduce summed one row). The writer runs no rendezvous, scatter or gather. bfloat16 statistics only: the reduce the copy replaces rounds a float32 row through the FPU, the copy does not (a float32 cell differed in 13 % of its elements when tried), so float32 statistics keep the rendezvous path.
- **Row-scoped solve** (compile-time `solve_row_scoped = !solve_packed`). In the unpacked solve each stat tile carries one channel column on row 0 and only row 0 is read afterwards. The chain's SFPU elements are replaced by kernel-local `Row*` chain elements that call the same SFPU routine with `VectorMode::R` and 2 iterations per face: 4 SFPU iterations per tile instead of 32. This is the one raw-LLK spot of the op (the chain elements take no vector mode or iteration count; documented at the head of the compute kernel). The packed solve is untouched.
- **What gates the pivot first.** The root's pivot needs its rows, the spread constants and the SUM scaler. The reader issues the pivot rows (and a block that is one load batch) first, builds the spread constants while they are in flight and lands them; the root's writer, idle until the first hand-over, builds the scaler at the same time. A worker's reader keeps its scaler: its load then starts behind the root's pivot read on the DRAM (with the workers' scaler on their writers the flagged multi-core profile was 3 % slower, measured).

### Refinement 10: what was added to the blocking scheme

- **Row-scoped packed solve.** The solve chain's SFPU elements visit only the rows of a solve tile that carry a channel column: `solve_valid_rows` = 1 (a row tile per column) or `solve_rows_per_tile` (packed). While those rows lie in faces 0 and 1 (at most 16) the chain runs `VectorMode::R` with 2 SFPU iterations per 4 rows; above that it runs whole tiles through the helper elements. Derived in the compute kernel from the plan's `solve_rows_per_tile`; no new knob. Rows past the valid ones are never selected by `unpack_stat_rows`.
- **Per-chunk moment hand-over.** `moments_block` hands a chunk's `[sum(d)][sum(d*d)]` rows to the writer when the chunk is done (per-core runtime `moment_chunk_cols`: the stream chunk, or the whole block on the tail-masking core), and the writer scatters them to the root at once. The gather wire format and the root's reduce are unchanged; only the last chunk's rows are left for the moment the late cores all finish.
- **Load throttle** (`LOAD_AHEAD_CHUNKS`, `plan["load_ahead_chunks"]`, per-core runtime argument, credit CB `cb_load_credit`). The reader of a streamed block issues a chunk's reads only once the compute kernel is done with the chunk `LOAD_AHEAD_CHUNKS` before it. Off (0) for blocks with no more chunks than the look-ahead, for unstreamed blocks and on the tail-masking core.

## Banked split (Refinement 12)

A second work split inside regime `resident_row_split`, selected by the plan; the scheme (resident block, shared pivot, gather on a root, scale / shift multicast) and the block schedule are unchanged.

- **Why.** Measured on the flagged profile with a NoC trace: under the row split every core holds all `tensor_cols_tiles` columns, i.e. writes to every DRAM bank, and the store is a merging chain on the write NoC (cores finish between 41 and 65 us, every bank at about half its 47.2 B/cycle). A whole-grid interleaved store tops out near 229 B/cycle on this chip; one bank per core reaches the chip's 377 B/cycle. The bank order a core walks (the stagger) does not move it.
- **Axes.** Channel columns are an independent axis (groups do not interact), so the split cuts them down to ONE tile column per core, the column being a DRAM bank when `tensor_cols_tiles` equals the number of banks. The row axis stays a dependent axis combined on the group root, exactly as in the row split.
- **Core assignment** (`_banked_columns`, `_banked_work_split`). The cores of a tile column are one column of the grid, on the side of the chip its bank's endpoint is on (the distinct x of `device.get_optimal_dram_bank_to_logical_worker_assignment(NOC_1)` are the first grid columns of the sides; a bank takes a column of its side). The grid column is the combine group (`cores_per_sample = grid_y`), its first core the root. Nothing is shared between two banks then: on the write NoC a core's packets go up its own grid column and along its bank's endpoint row; on the read NoC the data leaves along the endpoint row and turns into the group's grid column.
- **Slots: what keeps the bits.** A core's block is `num_slots` slots of `block_rows_tiles` tile rows each. A slot is one row range of the one-chunk row split (a core of that plan), and `moments_block` hands over one pair of moment rows per slot, which the writer scatters to that range's gather row (`index_in_group + slot`). The root's gather holds the same rows in the same places as the row split's (per column), so every sum is taken over the same tiles in the same order: bit-identical outputs (checked on 11 geometries). The ranges of a core all have the same number of rows (the kernels walk slots x rows), so the cores of a grid column are dealt to the runs of equal ranges in proportion to their tiles.
- **Kernels: one compile-time flag, `row_slots`.** The walks over slots (stream chunks, throttle credits, centre, both moments, normalize, scatter, store) are the existing ones; a slot used to be a tile column of the block and is now a row range of its one column. What differs: the page of (slot, row) in reader and writer; the per-column operand of a slot (pivot, scale, shift), which is the block's one tile for every slot (`InputTileMapping::Scalar`); the gather row of a slot; and the nominal count of the rendezvous CBs, `handoff_tiles = 2 * max(Wb, slots_nominal)`, against which the root's payload (`payload_tiles = 2 * Wb`) and a short block's hand-over are padded.
- **Block knobs.** `BANKED_SPLIT` (policy switch), `BANKED_MIN_SAMPLE_TILES` (0: every sample that has the ranges), `BANKED_LOAD_BATCH_TILES = 2` (reads in flight per core: the readers of one bank flood its request path with more), `BANKED_OUTPUT_DEPTH_BATCHES = None` (output window = the block). The stream chunk (`STREAM_CHUNK_TILES`, now counted in slots) and the load throttle (`LOAD_AHEAD_CHUNKS`) are the row split's.
- **Where it does not apply** (the plan keeps the row split / channel chunks): tile columns that are not the banks (`tensor_cols_tiles` != number of banks), several samples, a padded tail (the in-place mask is written against a one-chunk block), groups wider than a tile column or straddling columns, fewer tile rows than a grid column has cores, a device that does not offer a grid column per bank on its side, shard-resident inputs.

## Spread exchange (Refinement 13b)

A third way to split the channel axis of `resident_row_split`, for straddling groups whose period does not fit one combine group. The workers are group-agnostic (per-column sums only), so a channel chunk narrower than a group period is the same chunk as any other, with its own root, gather and multicast. Only the root's `spread_groups` mixes columns, and its contraction (row tiles x membership tiles -> one group-space row tile, lane = group) is linear in the columns: a chunk root contracts its own columns to a PARTIAL group-space row, the roots of the period trade those rows, and each expands the sum for its own columns.

- Named block operation: `spread_groups` (root), unchanged in shape. Between its contraction and its scale the partial goes out on `cb_spread_out` and the sum of the period's partials comes back from `cb_spread_in` (one `reduce` over the roots' rows). Twice per block: for the pivot (1 run) and for the statistics (2 runs).
- Cross-core step (writer, root): row 0 of a partial to row `spread_peer_index` of the run's tile on every root of the period, itself included (unicast writes, as the gather), then one increment of `SEM_SPREAD` per root; a round is handed to the compute kernel once `spread_peers` arrivals are counted. Arrivals are counted cumulatively (`wait_min`, never reset) and the two rounds land on different tiles, so no root can overwrite or miss a round.
- Membership tiles (reader, root): those of the chunk's columns, i.e. the walk starts at channel `32 * (block_col_start % group_period_tiles)` of the period.
- Knobs: `SPREAD_EXCHANGE` (policy switch), the chunk count (chosen by `_select_plan` like any chunking that has to fit), `spread_peers` / `spread_in_tiles_per_run` (derived).
- Cost: all-to-all between the roots of a period, `3 * spread_peers^2` rows per block. A hub (one root sums and sends back) would be `6 * spread_peers` rows and one more hop; not built, the rows are 64 to 128 B.

## Compact statistics (Refinement 14b)

A scheme change of the statistic transport for one regime: `shard_resident`, straddling groups, shards of whole
group periods (`compact_stats`, knob `SHARD_COMPACT_STATS`). The per-column plan keeps one row tile per channel
column and statistic in every rendezvous CB and work ring (13 `Wb` tiles on a root); a shard as wide as its group
period cannot be cut into narrower chunks, so at `Wb` = 25 float32 that is 1.3 MB next to the blocks.

What changes in the block schedule (same phases, same helpers):

| Phase | Per-column plan | Compact |
|-------|-----------------|---------|
| publish_pivot_block | root: `Wb` pivot rows, multicast as row tiles | the same rows; the root's writer packs them 32 columns to a tile, multicasts `P` tiles, every writer unpacks them into `cb_bcast_in` |
| moments_block | `2 * Wb` row tiles handed to the writer, 2 face rows per column and statistic scattered to the root | each statistic's rows are contracted to group space on the core (`contract_groups`, K = period against the core's own membership tiles): `2 * Gc` tiles, one row per core in the root's gather |
| solve_group_stats_block | gather reduce -> spread (contract, scale, expand) -> solve on `2 * Wb` row tiles | gather reduce (group space) -> `scale_groups` -> `expand_groups` one statistic at a time -> the writer packs the rows -> the same solve chain on `2 * P` packed tiles, in place, against packed weight / bias rows |
| normalize_block | scale rows and shift rows in `cb_bcast_in`, shift expanded into `cb_work_b` | scale rows in `cb_bcast_in`, shift rows on the pages of `cb_work_b` (`cb_shift_rows`), expanded in place |

Why group space for the moments and packed rows for scale / shift: the contraction is linear, so it commutes
with the sum over the cores, and a group-space tile is the smallest thing that carries a period's statistics. The
scale and shift are per channel once the weight and bias are applied, so they cannot stay in group space; packed
rows (row j of a tile = the lanes of column j) are the smallest per-channel form, and the affine step is
element-wise on them. Packing and unpacking are row copies inside L1 over the NoC, exact in any format (the
matmul row selectors of the packed solve take a float32 row at the FPU's operand precision).

Precision: the same count of FPU roundings as the per-column plan (reduce, contraction, gather reduce,
expansion), in another order. Measured against torch, float32: 0.00092 relative RMS on the wide shard; on small
shards 0.0008 to 0.0013 compact against 0.0008 to 0.0011 per column.

Fixed work added (compact only): the membership tiles on every core (one element per lane), `2 * Wb` L1 copies
per packed or unpacked statistic, one writer <-> compute round trip on the root (packed e, s in; scale, shift out).
Policy `"fallback"` keeps every plan that fits today on its per-column buffers and its bits.

## Exact statistics (aten_group_norm Refinement 1)

Why: the matrix unit reads every operand through SrcA / SrcB, which hold a 10-bit mantissa (tf32). The engine passed
float32 statistics through it at five places (the column sum of the second-moment rows, the gather reduce over the
cores, the group spread matmul and its constant k, the solve's CopyTile, the scale / shift operands of normalize), and
stored d = x - pivot in bfloat16 off the grid of x. Measured on the R1 cells (probe, chip 7): rstd off by 1.6e-3
relative (mean), mean off by 1e-3 sigma, 35-50 % of the bfloat16 outputs not the float64 result rounded once. The
contract is >= 99 %.

Plan flags (engine, single source `_build_plan`): `exact_stats` = `EXACT_STATS` and a bfloat16 input with float32
statistics, interleaved (not the shard regime, whose moment walks are row-major), not compact statistics, not solo;
`exact_spread` = `exact_stats` and not the spread exchange; `exact_normalize` = `EXACT_NORMALIZE` on the same
eligibility; `zero_pivot` = `exact_stats` and not the grid pivot.

| Step | Native (tf32-grade) | Exact |
|---|---|---|
| pivot | grid pivot: tight groups on the data's step, others on 16x the largest sample's step; narrow groups / the exchange: the plain mean | tight groups (4 samples within 2^-2 of the first, one sign): the grid pivot on the data's step (then x lies in [p/2, 2p] and d = x - p is exact in bfloat16); any other group, narrow groups and the exchange: p = 0 (d = x). The grid's rounding constant for a group that is not tight saturates the exponent (`PIVOT_GRID_LOOSE_ZERO_BITS`), so (p + c) - c = 0; narrow groups get a pivot spread constant of 0. CPU model: inexact d <= 0.35 % at any mean / sigma, cancellation e^2 / v <= ~225 only for groups that are not tight at mean ~ 15 sigma |
| sum(d), per core | FPU column reduce of bfloat16 d (exact operands) | unchanged |
| sum(d*d), per core | FPU d*d accumulated per lane in DEST (exact products), then FPU column sum of the float32 rows | the rows go to `cb_work_a_fp32` (id unpacked to DEST) and are summed on the SFPU (`ReduceFp32Mode::Accurate`) |
| sum over the cores (root) | FPU reduce of `cb_gather` | SFPU reduce (`cb_gather` tagged `UnpackToDestFp32`) |
| group spread (root) | FPU matmuls against k-scaled matrices / membership tiles | the same matmuls, k-free (stats matrix 0 / 1); each statistic row is split in DEST into three tf32-exact parts on rows 0 / 4 / 8 (`SplitStatRows`, raw SFPI: a matmul keeps rows apart, so the parts' images land on the same rows) and added back by a 3-row SFPU sum with k in fp32 (`SumStatRows`), fused with the next split; the last sum is the solve chain's first step. Groups of several tile columns: per-tile matmul, then an SFPU column reduce over the group's tiles, then a lossless copy onto the group's columns |
| solve | CopyTile of e, s through SrcA | CopyTile through `cb_work_a_fp32` (unpacked to DEST) |
| normalize | FPU: d x scale (row broadcast through SrcB) + dest-reuse add of shift tiles (DEST -> SrcA) | `exact_normalize`: y = shift + d * scale in one fp32 SFPU multiply-add (`Addcmul`, value 1), scale and shift rows broadcast into DEST by the unpacker's lossless 32-bit row broadcast (`unary_bcast` of `cb_scale_shift_fp32`, unpacked to DEST); the packer rounds y once |

Result (R1 cells, channels_last, no affine): 99.63-99.98 % of the outputs equal to the float64 result rounded once,
the rest one ULP; also 99.85-99.98 % on the two-pass regime (1, 262144, 256), wide straddling periods
(1, 4096, 960) and large-mean data. With exact statistics but the native normalize: ~50 % (the knob's off position).

Cost (device time, median of 2, chip 7; `tests/ttnn/unit_tests/operations/aten_group_norm/perf_r1_exact_stats.py`):

| Call (channels_last) | native | exact stats | exact normalize | both (R1) |
|---|---|---|---|---|
| (2, 1024, 320) G 32 | 38.6 | 47.0 | 40.2 | 49.7 |
| (2, 1024, 64) G 1 | 11.5 | 14.8 | 12.1 | 15.3 |
| (1, 256, 64) G 64 | 6.6 | 7.5 | 6.8 | 7.6 |
| (2, 1024, 320) G 32 large mean | 39.3 | 47.2 | 40.3 | 49.8 |
| (2, 16384, 320) G 32, packed weight / bias | 149.8 | 160.2 | 158.5 | 178.1 |
| (1, 16384, 512) G 32, packed weight / bias | 122.4 | 131.1 | 127.9 | 142.2 |

Where it goes (device zones, (2, 16384, 320)): the root's combine span (last scatter -> scale / shift sent) 14-15 ->
26.5 us (SFPU gather reduce on 2 * Kt * Wb = 40 tiles, split, two matmul stages, sums); the normalize's per-core
compute floor 16 -> 45 us (per tile: two lossless row broadcasts ~0.13 us each, the SFPU MAD ~0.14 us; the chain
cannot hoist its inits with three CB readers), which exceeds the write time of most cores; the slowest cores
(write-bound, grid edge) go 77 -> 82-90 us. Levers not taken (see changelog): an FPU normalize on exact parts (shift
broadcast into DEST, then d x scale_hi and d x scale_lo accumulated by the FPU into it), and fewer, packed statistic
tiles on the root.

## The ATen entry (aten_group_norm Refinement 2)

**weight / bias as `(C,)` TILE tensors** (plan `affine_tiled`, CT arg of the same name). Channel c of a rank-1 TILE
tensor is row 0, column c % 32 of tile c / 32: the 16-element row 0 of face 0 (columns 0-15) and of face 1 (16-31).
The packed form had the same 32 channels as stick j. So the root's reader takes, for tile column j of its chunk, two
face-row reads at offsets 0 and `16 * 16` elements of tile `affine_stick_start + j` into the existing staging
(`half_stride` = the NoC DRAM read alignment apart: a DRAM read's L1 offset must match its source's modulo 64 on
Blackhole), and the same two L1 copies place them on their solve rows. No host packing, no other op. The packed
ROW_MAJOR form stays accepted by the engine (its native API and perf scripts).

**mean / rstd** (plan `write_stats`; `gen_group_norm(stats_outputs=...)`). Torch's statistics are the group's mean
and 1 / sqrt(var + eps), in x's dtype here, rounded once from float32. Where they come from on a group root:

| Value | Realization | Cost on the path every core waits for |
|---|---|---|
| mean = pivot + e | a short chain ahead of the solve: CopyTile e (the solve's own operand, summed parts and all), CopyTile the pivot rows (kept in `cb_bcast_in` on the root until here, read through `cb_pivot_stats_fp32`, unpacked to DEST), add, pack into `cb_stats_rows` | the chain (Wb tiles); then the pivot is popped, and the scale / shift payload lands on its pages as before |
| rstd | the solve chain itself: rstd stays in D1, the scale is made in D2 (weight given) and the bias rows go to D3 (4 fp32 DEST slots at half-sync), and D1 is packed into `cb_stats_rows` too | one more pack per tile |

`cb_stats_rows` is an id on the work ring the solve does not read (empty from the spread to the end of the block);
the root's reader takes the values and pops it, and the compute kernel reclaims the ring (`reserve_back`) before its
next use. Out is bit-identical with and without statistics (measured).

Who writes what (engine `_stats_roles`, host; reader, device). The statistics are (N, G) tiles: sample n is row
n % 32 of tile row n / 32, and the 32 groups of a tile column (a **window**) are that row's two 16-element face rows.

| Role | Which root | What its reader does per block |
|---|---|---|
| owns groups | the root whose channel chunk holds the group's first channel (each group exactly once) | reads lane `(g * C/G) % 32` of its column's mean / rstd row tile, rounds it to bfloat16 (nearest even, NaN kept), stores it in the 32-element row image of window g / 32 (`cb_stats_stage`, zeroed over the NoC first) |
| owner of window w | the root that owns group 32 w | writes the window's row whole: 2 face-row writes per statistic (32 B, 16-byte aligned, disjoint from every other root's), and, for the last sample, zeros down to the end of the tile (from `MEM_ZEROS_BASE`) |
| contributor | a root whose first group is not on a window boundary (its first window is someone else's) | sends that row image (zeros off its own lanes) to row `rank` of the owner's landing tile (per block), then one `SEM_STATS` increment; only an owner's last window can have contributors, and it ORs their rows in after `wait_min(contributors * (block + 1))` |

Why not each root writing its own groups straight to DRAM: a root's groups do not start or end on 16-element face
rows in general (3 chunk roots of one group each at (2, 96, 16, 16) G 3; 8 banked roots of 4 groups at
(1, 256, 128, 128) G 32), and sub-16-byte writes from different cores into one word are not a NoC guarantee. Why not
one gathering core for everything: the owner of a window is already a root of that sample, so the gather is
per window, with at most 31 contributors, and windows that one root covers alone need no gather at all.

Measured (device kernel time, channels_last, perf_r2_aten_entry.py, two calls each, us): out only unchanged (R1
cells 49.5 / 14.9 / 7.4 / 49.5 against 49.7 / 15.3 / 7.6 / 49.8; SDXL (2, 16384, 320) with the (C,) TILE weight /
bias 178.5-179.7 against 175.4-178.5 with the packed sticks, (1, 16384, 512) 143.4-144.3 against 143.1-144.3);
statistics written: (2, 320, 32, 32) G 32 52.6 -> 55.4-56.5, (2, 96, 16, 16) G 3 9.2 -> 9.7-10.0, SDXL UNet
178.5 -> 180.2-183.7, VAE 143.4 -> 144.4-146.9. The cost is the mean chain ahead of the multicast (a first version
that ran the whole of rsqrt again there cost +7.5 us at (2, 320, 32, 32)).

## Exact pivot of a float32 input (Refinement 15)

Why: the FPU reads its operands at a 10-bit mantissa. The plain pivot is a mean taken by it (twice truncated: the
column sums of truncated values, then the spread matmul) and broadcast by it, so it lies up to 2^-9 of its own
size away from the group. That is harmless while the spread of a group is larger than that; it is not when the
mean is large against the spread (x in [1e6 - 64, 1e6 + 64): pivot 999424, d = x - pivot in [512, 640] read at a
step of 0.5 to 1, moments off by 40 % of the variance) and it can never centre a constant group to 0 (1e38: d of
1e35, whose square is not a float32; 1e-37: the mean is flushed to 0 and d = x).

Scheme (`EXACT_PIVOT`, plan `exact_pivot`; float32 input, float32 statistics, a block of whole groups):

| Step | Where | What |
|---|---|---|
| r | root reader | one element of each group (row 0 of the block, the group's first channel), copied bit for bit onto the group's lanes of one tile per channel column, row 0 onto the other rows by doubling copies inside L1 (`cb_pivot_rep`, on the pages of `cb_handoff_out`) |
| m | root compute | x - r of the pivot rows in DEST (both operands unpacked straight to it), then the reduce and the spread of the plain pivot: the mean of the difference, which the FPU's 10 bits resolve |
| p = r + m | root compute | r from DEST plus m broadcast over the rows, packed over r: whole pivot tiles in the ordinary pivot hand-over and multicast |
| centre | every core | d = x - p with both operands unpacked straight to DEST (`cb_pivot_full`, an id on the pages of `cb_bcast_in`): no row broadcast, which goes through the FPU's operand register |

A constant group has r = x, m = 0, p = x and d = 0 exactly, so its output is exactly the bias. No buffer is added
(three ids on existing pages, see l1_ledger.md).

Regime per block (`EXACT_PIVOT_REGIME = "dynamic"`): the exact pivot costs the root one copy round and two SFPU
passes per channel column of the block. The root's reader therefore looks at `PIVOT_SAMPLES` = 4 elements of each
group (spread over its lanes and the first rows); a group is tight when its first element is not zero and the
others all have its sign and lie within 2^-`PIVOT_TIGHT_BITS` (2^-6) of it, compared as integers. A block with a
tight group takes the exact pivot; any other block takes the plain pivot and the broadcast centring, operation for
operation what they were (outputs bit-identical to the knob off, measured). The verdict is one word behind the
per-group values, read by the root's compute kernel (`read_tile_value`, the same value on the three threads) after
the plain column sums, which it starts with either way, and carried to the group's cores behind the pivot tiles
of the multicast. The exact pivot is valid for any block, so a block that is called tight without need only pays
its cost. Compact statistics have no page for the word: their blocks always take the exact pivot (the writers
there copy row 0 of the unpacked pivot rows onto the rows).

Measured (Blackhole 11 x 10, device kernel duration, median of 3; off / dynamic on ordinary data / always):
[1,1,4096,256] float32 G 32 on 80 cores 29.5 / 29.6 / 29.7 us; [1,1,1024,1024] G 32 on 108 cores (blocks of one or
two tile rows, 8 columns) 43.8 / 45.4 / 53.9 us; [1,1,32,32] 5.67 / 5.88 / 8.04 us.

## Grid pivot of a bfloat16 input (Refinement 15c)

Why: d = x - pivot is stored back into the bfloat16 block (`centre_block` is in place), and the packer truncates.
An element whose bfloat16 step is coarser than the pivot (|x| in [4, 8): 2^-5; the pivot of zero-mean data:
thousandths) is stored as x - pivot cut to that step, off by up to the step, while the shift (-e * scale) is exact.
The extremes of a large sample then carry about pivot * scale * weight on top of the truncation of the output
itself (also 2^-5 at |y| in [4, 8), here and in the native op): 0.052 to 0.058 against a native bound of 0.05 /
0.06. The pivot identity holds for any pivot, so the pivot is moved to where d is exact.

Scheme (`PIVOT_GRID`, plan `pivot_grid`; bfloat16 input, fp32 DEST, a block of whole groups):

| Step | Where | What |
|---|---|---|
| step | root reader | per group, integer work on `PIVOT_GRID_SAMPLES` = 4 of its elements (the lanes and rows the exact pivot's regime samples): the exponent of the largest gives its bfloat16 step, 2^(exponent - 7). Tight group (one sign, all within 2^-`PIVOT_GRID_TIGHT_BITS` of the first, compared as integers): that step times 2^`PIVOT_GRID_TIGHT_MARGIN_BITS` (0). Any other group: times 2^`PIVOT_GRID_MARGIN_BITS` (4) |
| c | root reader | c = 1.5 * 2^23 * step in the statistic format, in `cb_pivot_rep` (the exact pivot's id on the pages of `cb_handoff_out`; float32 against bfloat16 input, the two never meet) |
| p <- (p + c) - c | root compute | in the fp32 DEST: the 24-bit sum p + c ends at the step whatever way it is rounded, the difference is exact. Then the ordinary pivot hand-over and multicast |
| centre | every core | unchanged: the FPU's broadcast subtraction. A pivot on that grid has at most 8 significant bits, which the FPU's operand keeps |

Which step. d = x - p is exact when p is a multiple of the step of x and the result has 8 bits. A wide group
(zero-mean data, anything spread over binades): the samples are below the group's largest elements (4 samples of a
normal: the largest of them is 0.25 sigma or more in all but 0.15 % of groups; the group's extremes are 5 sigma),
so the step is taken 4 binades up, a multiple of the step of every element up to 16 times the largest sample. The
pivot then moves by at most 1/16 of the largest sample, and the samples of a group that is not tight are spread
over at least a quarter of their size: e^2 / v stays below 1. In practice the pivot of zero-mean data becomes 0
and d = x. A tight group (a mean that is large against the spread, a constant): |d| is small against |x|, so d
has few bits on the data's own grid; a coarser grid there would put e several steps away from a spread of less
than a step (e^2 / v of 16 and more at a margin of 2, which the FPU's 10-bit moments do not carry). A constant
group gets p = x and d = 0 exactly. Samples that are all 0 give a step below any pivot: the plain pivot.

Two realisations of the rounding, by the group width (kernels: `pivot_grid_scalar`):

| Groups | Reader | Root compute |
|---|---|---|
| whole tile columns (C/G a multiple of 32, not straddling) | one word per channel column (the first of its tile) | two row-scoped scalar SFPU operations on the spread matmul's own DEST tile, in `matmul_block`'s post-compute hook (`RoundPivotToGrid`; c through `read_tile_value`). No pass of its own |
| narrower, or straddling tile columns | c on the group's lanes, row 0 of a tile per channel column | the spread packs into `cb_work_b`; one chain over the `Wb` pivot row tiles (CopyTile p, CopyTile c, row-scoped add, row-scoped sub, pack over c) |

Where the reader does it: the constants of a block that is read from DRAM are built behind the block's first
issued reads (while they are in flight), not ahead of the root's own load; the compute kernel needs them only
after its reduce and spread of the pivot rows.

Where the knob is off, and those calls keep their bits and their time:
- a 16-bit DEST (the rounding needs the 24-bit sum; the gated configurations of `test_gen_group_norm_vs_native.py`
  are all there), a float32 input (its d is stored at 24 bits; the exact pivot);
- the spread exchange (a root holds a part of each group, and the group's roots would have to round by one step);
- groups under `PIVOT_GRID_MIN_GROUP_CHANNELS` = 4 channels, and a block of more than
  `PIVOT_GRID_MAX_BLOCK_GROUPS` = 32 narrow / straddling groups: the reader's work is per group (4 samples of about
  10 ns) and serial on the pivot that every core of the group waits for (a 16-column block of 128 groups of 4:
  +6.5 us on 26.6 us; of 64 groups of 8: +3.8 us; of 512 groups of 1: +17 us, measured before the caps).

Measured (Blackhole 11 x 10, device kernel duration, median of 3, knob off -> on; bfloat16, fp32 DEST, random
normal data; maximum absolute error against torch off -> on):

| Call | Groups | us off -> on | error off -> on |
|---|---|---|---|
| [1,1,32,32] G 1, 1 core | whole columns | 5.19 -> 5.66 | 0.0146 -> 0.0138 |
| [1,1,64,48] G 4, 2 cores | 12 channels, straddling | 9.65 -> 10.40 | 0.0242 -> 0.0194 |
| [1,1,4096,256] G 32, 80 cores | 8 channels | 16.57 -> 16.42 | 0.0433 -> 0.0337 |
| [1,1,1024,1024] G 32, 108 cores | whole columns | 31.15 -> 31.33 | 0.0462 -> 0.0308 |
| [1,1,1024,1024] G 8, 108 cores | 4 tile columns | 30.81 -> 31.31 | 0.0419 -> 0.0268 |
| [1,1,16384,256] G 16, 80 cores | 16 channels | 40.64 -> 41.05 | 0.0448 -> 0.0269 |

The cost that is left is fixed, on the root: about 0.45 us with scalar constants (the reader's reservation and
samples, one `read_tile_value` and two SFPU calls per column) and about 0.75 us with the chain (its own setup);
from 80 cores up it is inside the noise because the pivot is ready before the group's cores have their blocks.
Not removed: the output's own truncation to bfloat16 when it is packed (a step of 2^-5 at |y| in [4, 8)), which is
now the whole error of an extreme element and is the native op's too.

## Streamed two pass (Refinement 15b)

Regime `streamed_two_pass`: an interleaved input whose slice per core fits no resident plan (inputs from about
100 MB on a 110-core grid, or less L1 than `L1_BUDGET_BYTES` free). The scheme is unchanged: a shared pivot, per
channel `sum(d)` / `sum(d*d)` gathered on a group root, one solve, one scale / shift multicast. What changes is
that the block does not stay in L1 between the moments and the normalisation, so it is read twice.

- **Axes and split.** The banked split's: channels (independent) cut down to ONE tile column per core, positions
  (dependent) split over the `cores_per_sample` cores of the column and combined on their root; here also with
  several samples (a combine group is one tile column of one sample). The block of a core is cut along positions
  into **sub-blocks**, the slots of the block (`row_slots`): `sub_block_rows_tiles` tile rows each, the last one
  what the core's rows leave (a smaller runtime extent of the same operations, `last_slot_rows`).
- **Block schedule** (the Phase 0 operations; what is new is the loop they sit in):

```cpp
publish_pivot_block();                                   // root, unchanged
for (sub_block : block) {                                // pass 1
    load_block(sub_block);                               // into the ring
    centre_block(sub_block); moments_block(sub_block);   // one hand-over of moment rows per sub-block
}                                                        // each sub-block is popped: it is let go
combine_moments_block();                                 // a gather row per sub-block; solve unchanged
for (sub_block : block) {                                // pass 2
    load_block(sub_block);                               // read again
    centre_block(sub_block); normalize_block(sub_block); store_block(sub_block);
}
```

| Operation | Block shape | Resident across it | Intended frequency of fixed costs |
|-----------|-------------|--------------------|-----------------------------------|
| `load_block` | 1 sub-block (`rows x 1` tiles) | ring of `TWO_PASS_RING_CHUNKS` sub-blocks | 1 reserve + 1 push per sub-block and pass, 1 barrier per `load_batch_tiles` reads |
| `centre_block` | 1 sub-block | pivot row (kept in `cb_bcast_in` over both passes) | 1 chain init per sub-block and pass |
| `moments_block` | 1 sub-block -> 2 row tiles | centred sub-block | 2 reduce inits + 1 chain init per sub-block; 1 hand-over, 1 write barrier |
| `combine_moments_block`, `solve_group_stats_block` | unchanged | - | per core 1 semaphore increment; per group 1 solve, 1 multicast |
| `normalize_block` | 1 sub-block | scale row, shift tile | 1 chain init per sub-block (the shift is expanded once per block) |
| `store_block` | the block, `store_batch_tiles` at a time | - | unchanged |

- **Knobs** (plan, single source): `TWO_PASS` (policy switch), `TWO_PASS_RING_CHUNKS` = 2 (sub-blocks in the
  input ring: the next one loads while this one is worked on), `TWO_PASS_OUTPUT_DEPTH_BATCHES` (the row split's
  output window), and the derived `sub_block_rows_tiles`: the most tile rows whose plan fits the budget, evened
  out over the rows of a core. The kernels take one compile-time flag (`two_pass`) and the ring quantum
  (`sub_block_tiles`); the chunk of the block is one slot (`stream_cols` = 1).
- **Mechanism caps.**

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| Aliased `cb_input_tiles` / `cb_centred_tiles` as a ring | both ids must wrap together, and a sub-block must be one linear run | every push and pop of either id is `sub_block_tiles` pages (the nominal sub-block), whatever the sub-block's rows; the capacity is a whole number of them | A short last sub-block leaves the ring off a sub-block boundary: the centred tile lands on another page than the one it was read from, and a later sub-block straddles the ring end. |
| `cb_handoff_out` per sub-block | the writer must pop a sub-block's rows before the next ones are packed | one hand-over (`handoff_tiles` = one sub-block's rows) per sub-block, popped behind a write barrier | The moment rows of a sub-block are overwritten on the wire. |
| `cb_bcast_in`, two payloads | the multicast destination must be one address on every core | every core pushes the pivot payload, then the scale / shift payload, and pops both at the end of the block | The scale / shift payload lands on the pivot the second pass still reads. |
| Gather rows | `gather_rows` = the sub-blocks of a group, the same in every group | every (sample, tile column) has the same rows per core and the same sub-block size | A group with fewer rows than the nominal count leaves gather rows unwritten (stale L1 in the sum). |

- **Where it does not apply** (the call is refused with the plan, as before): groups wider than a tile column or
  straddling columns (a core holds one column), `H*W` not a multiple of 32 (the tail mask is written against a
  resident block), more (sample, tile column) pairs than cores, and resident shards (their split is the
  caller's).
- **Placement.** The banked split's where the tile columns are the DRAM banks and a grid column divides among
  the samples (`_banked_columns`: a bank's cores on its side of the chip, a group a run of a grid column);
  otherwise consecutive row-major runs. Each core reads and writes one bank either way (page `(row, col)` lies
  on bank `col % banks`).
- **Float32 input.** The exact pivot (Refinement 15) is per block and does not depend on the block being
  resident: the pivot tiles stay in `cb_bcast_in` (`cb_pivot_full` is an id on them) and both passes centre in
  DEST. Both passes pack the centred sub-block and read it back, so nothing is read through `cb_input_tiles` by
  the FPU.
- **Precision.** The moment sums are taken per sub-block and summed by the root's gather reduce, as the banked
  split takes them per slot. Measured against torch (relative RMS): bfloat16 with a 16-bit DEST 0.0083 to 0.0086
  on 134 / 537 MB (140 gather rows; the default tolerance is 0.13), float32 0.0011. Tried and removed: centring
  and normalising in ONE chain in pass 2 (`x - pivot` kept in DEST, scale and shift as DEST-reuse operands). It
  saves a pack and an unpack per tile and was expected to keep the pivot in elements whose bfloat16 step is
  coarser than it; measured it is less accurate (float32, exact pivot: maximum error 0.004 -> 0.020; bfloat16
  under an fp32 DEST: relative RMS 0.0024 -> 0.0036), because DEST handed back to the FPU as an operand is
  coarser than a stored tile read by it.

### The L1 that is free

`L1_BUDGET_BYTES` stays the budget every plan is first chosen against, so a call keeps its plan wherever its CBs
fit. Before dispatch the entry point reads the lowest allocated L1 address of the device
(`ttnn.get_memory_view`, about 15 to 50 us on the host) for an interleaved input; where the plan's CBs would reach
it, the plan is chosen again against the free bytes less `L1_FREE_MARGIN_BYTES`, rounded down to
`L1_BUDGET_QUANTUM` (16 KiB: one program per quantum, not per byte), with the same selection function (a resident
plan that fits what is free comes before the streamed two pass). The budget is part of the program key, so the
call under pressure is one more program and the call after the other tensor is gone finds the first one again.
A plan that fits nothing that is free is dispatched as before (the device refuses it).

### Perf lamps (not taken here)

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| One read per tile | Where the tile columns are the banks, the tile rows of a column are consecutive pages of ONE bank: a sub-block is one contiguous run of `rows * T_in` bytes | One `noc_async_read` per sub-block (and one write per output window) instead of one per tile |
| Output window of 16 tiles | Pass 2 hands tiles to the writer two at a time | A window of a sub-block (costs a third of the ring) |
| Pass 1 packs the centred sub-block | Pass 1 only needs the moments of `d` | Both moments from DEST without storing `d` (the reduce helper reads a CB) |
