# tile_reorder

**Trick:** when the writer's barriers are on the critical path, coalesce into whole-page transfers and batch barriers — relocate whole tiles instead of writing sub-tile faces. Read on NoC0, write on NoC1. (On BH p150b a full-grid DRAM → DRAM move runs near DRAM bandwidth with either method and gains little: 1.18× at one tile-row per Tensix core, 1.02–1.04× at ~19 tiles; see below.)

**Measured on:** WH B0 n150 (regimes) · BH p150b 11x10 = 110 Tensix cores (`bh-50-special-adamjanovic-for-reservation-188663`, 1350 MHz)

**Op:** `tile_reorder(t, method="relocate" | "scatter")` — reverses column-tile order. `relocate` = one whole-page write/tile; `scatter` = 4 faces + barrier each (baseline).

**Run:** `scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_tile_reorder.py` (correctness + `test_tile_reorder_regimes`)

## When it helps / when it does not
**Rule:** coalescing pays whenever the **writer's barrier count is on the critical path** — 1 × 2 KB write + 1
barrier per tile instead of 4 × 512 B + 4 barriers. That holds for a remote-L1 output on both boards and for a
DRAM output on **WH B0 n150**; on **BH p150b** a DRAM-in, DRAM-out move on the full grid runs at ~360–370 GB/s
with `relocate` and with `scatter` at ~19 tiles per Tensix core, so DRAM bandwidth, not the writer's barriers,
sets the pace: coalescing gains only 1.18× at one tile-row per Tensix core and is flat (1.02–1.04×) at ~19 tiles.
A destination local to the writing Tensix core is flat on both boards.

**The shape is per board.** `(2048, 1024)` = 2048 bf16 tiles = 64 tile-rows is one tile-row (32 tiles) per Tensix
core on the WH B0 8×8 grid, but only ~19 tiles per Tensix core on the BH p150b 11×10 grid, where the "local shard"
output is then no longer local. BH p150b regime rows therefore use `(3520, 1024)` = 110 tile-rows = one per Tensix
core (the regimes test sizes the shape to the attached grid); the BH `(2048, 1024)` cells show the WH shape on that
grid. Input is DRAM interleaved (`TensorMemoryLayout::INTERLEAVED`) in every row; only
the **output** placement changes. Baseline = `scatter`, lever = `relocate`.

| Regime (same definition on every board) | WH B0 n150 · 8×8 = 64 Tensix cores | BH p150b · 11×10 = 110 Tensix cores |
|---|---|---|
| **Helps:** DRAM interleaved output, `(2048, 1024)` | 1 tile-row per Tensix core: 71 855 → 45 513 ns **1.58×** | ~19 tiles per Tensix core: 23 296 → 22 617 ns **1.02–1.04× — flat on BH** (DRAM-bandwidth-bound; probe) |
| DRAM interleaved output, 1 tile-row per Tensix core on BH, `(3520, 1024)` | not measured | 46 719 → 39 703 ns **1.18×** (small; `measure` regime) |
| **Helps:** L1 interleaved output (remote L1 banks), 1 tile-row per Tensix core | `(2048, 1024)`: 43 773 → 31 317 ns **1.40×** | `(3520, 1024)`: 37 658 → 23 400 ns **1.61×** (`(2048, 1024)`: 20 574 → 11 059 ns 1.86×, probe) |
| **Does not help:** L1 `HEIGHT_SHARDED` output, 1 tile-row per Tensix core matching the work split | `(2048, 1024)`: 23 666 → 23 515 ns **1.01×** | `(3520, 1024)`: 23 413 → 23 209 ns **1.00–1.01×** |
| Same output config at the wrong shape for the grid | — | `(2048, 1024)`, shard not local to the writer: 20 974 → 11 065 ns **1.90× — helps** (probe) |
| **Boundary** | helps for any non-local output (DRAM or remote L1) | helps for remote L1; DRAM output small (1.18×) to flat (1.02–1.04×), DRAM-bandwidth-bound |

**Why the boards differ:**
- **DRAM bandwidth.** With DRAM in and out, `(2048, 1024)` moves 8.4 MB; BH p150b's `scatter` already does that in
  ~23.3 µs (~360 GB/s) and `relocate` in ~22.6 µs (~370 GB/s), so cutting the writer's barriers buys only
  1.02–1.04×. At `(3520, 1024)` (14.4 MB) `scatter` falls to ~310 GB/s while `relocate` holds ~360 GB/s, hence its
  1.18×: coalescing only closes the gap up to the same DRAM-bound rate. On WH B0 n150 `scatter`
  takes ~72 µs (~117 GB/s) against a ~190 GB/s ceiling, and `relocate` closes most of that gap (~184 GB/s).
- **Grid size.** A shape sized to one tile-row per Tensix core on 8×8 is not on 11×10; size "local" shards to the
  attached grid or the local-shard row silently becomes a remote-write row (1.90×).

- **Helps** whenever the writer is on the critical path: the scatter writer waits for 4 serialized write round
  trips per tile instead of 1, so the time scales with the barrier count, not with the bytes. It holds for a
  remote **L1** target too (1.40× WH B0, 1.61× BH p150b), so the win is not specifically about DRAM bandwidth.
- **Does not help** when the destination pages are local to the writing Tensix core: each face write is a short
  NoC loopback, 4 of them fit inside the reader's one remote read per tile, and the reader sets the pace — or,
  on BH p150b, when DRAM bandwidth rather than the writer sets the pace (1.02–1.18×).

Correction to the claims above (and to the "Measured win" wording in `master.md`): the gap is caused by the
**per-face write barrier** (4 round trips per tile), not mainly by "higher achieved DRAM bandwidth" for bigger
transactions — on WH B0 n150 it persists with an L1-interleaved output (1.36–1.49×) and with tiny moves. A small
tile count is **not** a no-gain regime on WH B0 n150: 2 tiles measured 2.24×, 64 tiles (1 tile per Tensix core)
1.50×, 16 384 tiles (256 tiles per Tensix core) 1.62× (probe, DRAM → DRAM, 12 trials). Coalescing only stopped
mattering there once the writes became local; on BH p150b it also nearly stops for a full-grid DRAM → DRAM move (1.02–1.18×).

*How measured:* `test_tile_reorder_regimes`, `DEVICE KERNEL DURATION [ns]`, baseline/lever interleaved A,B,A,B,
median of 12 trials × 3 launches.
- **WH B0 n150:** at `(2048, 1024)` (one tile-row per
  Tensix core on the 8×8 grid).
- **BH p150b 11x10 = 110 Tensix cores:** the `(3520, 1024)` cells (one tile-row per Tensix core on 11×10, the shape
  the regimes test sizes to this grid) are `test_tile_reorder_regimes`, 3 passes (median of the pass medians;
  speedup min-max over passes); the `(2048, 1024)` cells are a probe of the same A/B at the WH shape, 3 passes.
  `bh-50-special-adamjanovic-for-reservation-188663`, 1350 MHz ([`report.md`](report.md)).

Reproduce: `scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_tile_reorder.py::test_tile_reorder_regimes`
(same regimes on any board, shape sized to one tile-row per Tensix core of the attached grid). Each regime carries
the speedup measured per architecture; the bound is derived from the number measured on the attached
architecture by `perf_test_utils.regime_bound` (helps: at least the lower of half the measured gain and the
measured number less a 10% noise margin; does not help: at most the measured high plus the margin), a missed
bound is re-measured once, an architecture with no measured number only logs, and `measure` regimes only log.
