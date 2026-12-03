# reduce_block — a 2-D `(Ht, Wt, NC)` reduce as per-output accumulate + SFPU-finalize vs the reduce library

**Problem type:** compute-bound: reduction  ·  **Concept(s):** an accumulate (FPU `add_tiles`) + within-tile SFPU-finalize reduce, applied per output tile over a full 2-D tile block (many output tiles), vs the matmul-reduce library — with a per-dim, per-width dispatch
**Profiled on:** `bh-50-special-adamjanovic-for-reservation-188663` · BH p150b 11x10 = 110 Tensix cores · 1350 MHz · single core
**Measured on:** WH B0 n150 (regimes; re-measured on `bgd-lab-22-special-adamjanovic-for-reservation-169096`) · BH p150b 11x10 = 110 Tensix cores (`bh-50-special-adamjanovic-for-reservation-188663`; overview, regimes, sweeps)

> Reading order: [`../master.md`](../master.md) → **this file** → run the CLI, and read the code only if you need to.

## The problem
A single-strip reduce that collapses a `1 × W` (or `H × 1`) row of tiles into **one** output tile is easy — but real reductions run over a full 2-D tile block `(Ht, Wt, NC)` and emit **many** output tiles (one per non-reduced position, per batch). The reduce library handles this, but its datapath folds the cross-tile sum and the within-tile reduction together in one matmul-with-ones per input tile, so it pays that datapath once per input tile. This example takes the "accumulate the tiles, then finalize once on the SFPU" fast path — which wins on a single strip — and drives it over general 2-D blocks to see whether it still wins when the output is many tiles, and where the crossover is per dim.

## What this isolates — and how
- **Concept:** a whole-block reduce built as a **loop over output tiles**, each one an independent *accumulate its input subset into a single DEST register (pairwise FPU `add_tiles(acc_to_dest)`) → finalize within-tile on the SFPU (`sfpu_reduce`, reads DEST in place) → `mul_unary_tile` for the `1/N` mean*, vs the library's matmul-reduce over the same block. The only per-dim difference is which input tiles feed each output:
  - **row** (reduce width): output `(nc, h)` ← the `Wt` tiles contiguous from `(nc*Ht+h)*Wt` → `Ht*NC` output tiles.
  - **col** (reduce height): output `(nc, w)` ← the `Ht` tiles strided by `Wt` → `Wt*NC` output tiles.
  - **scalar**: output `(nc)` ← all `Ht*Wt` tiles of the batch → `NC` output tiles.
- **Isolation setup (pure compute):** input sharded in L1 on one Tensix core, no DRAM. The measured `ns` is the on-core reduce pipeline only.
- **Why it's kernel-level:** "fold the reduce into the matmul datapath, per input tile" vs "accumulate then finalize on the SFPU, per output tile" — and which to dispatch — are kernel-author decisions.
- **A structural bonus, not just speed:** because each output tile uses **one** DEST register (accumulate, then finalize in place), the fast path reduces an arbitrary block one DEST at a time — it never hits the DEST/chunk limit the library's `REDUCE_COL` datapath chunks around.

## The methods being compared
| Variant | What it does | Why it should differ |
|---|---|---|
| `reduce_tile` *(baseline)* | the reduce library, default datapath (`ReduceAlgorithm::Auto → ReduceTile`, FPU matmul-with-ones), AVG so the `1/N` is per dim | — |
| `accumulate_via_add` | the reduce library with the opt-in `ReduceAlgorithm::AccumulateViaAdd` (accumulate + SFPU-finalize inside the library) | trades `N` matmul-reduce datapaths for `N` cheap adds + one SFPU finalize; pays a per-`reduce()`-call init |
| `accumulate_via_add_inline` | the same algorithm as a standalone hand-written kernel, with the one-time init **hoisted out** of the perf loop | the init-hoisted reference — shows the algorithm's steady-state cost without the per-call init `accumulate_via_add` pays |
| `dispatch` | picks `accumulate_via_add` when the reduced tile-count per output (`row=Wt`, `col=Ht`, `scalar=Ht*Wt`) `≥` a **per-dim** threshold, else `reduce_tile` | meant to be never slower than the library; the thresholds are one table for every arch, so on BH p150b it is slower for row at 4 reduced tiles (see *Reading of the result*) |

## CLI — measure your own shapes/params
This example is runnable on **any** block you care about, not just the predefined sweep:

```bash
python -m ttnn.operations.examples.reduce_block [options]
```

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--dim` | `{all,row,col,scalar}…` | `all` | reduce dimension(s) |
| `--variant` | `{all,reduce_tile,accumulate_via_add,accumulate_via_add_inline}…` | `all` | which path(s) to compare |
| `--shape` | `Ht Wt NC` (repeatable) | *(built-in sweep)* | a block to reduce; overrides the sweep, applied to every selected dim |
| `--trials` | int | `5` | timed passes; median ± std |
| `--kernel-iters` | int | `200` | in-kernel loop count (`1` = per-launch latency; large = steady-state) |
| `--report` | path | *(print only)* | also write the report |

```bash
# is the fast path worth it for a wide (32-tile) scalar reduce on my box?
python -m ttnn.operations.examples.reduce_block --dim scalar --shape 4 8 1

# a batched row reduce, both library and inline paths
python -m ttnn.operations.examples.reduce_block --dim row --shape 2 8 4 --variant reduce_tile accumulate_via_add_inline
```

## Measured result
*Illustrative — see the **Profiled on** stamp above, [`report_reduced_sweep.md`](report_reduced_sweep.md) and [`report.md`](report.md); re-run the CLI for your box.
Single core, bf16 input, fp32 output/accumulation, HiFi4; one output tile per reduce.*

| reduce dim | `inline` vs library @ 32 reduced tiles | measured crossover (reduced tiles) | note |
|---|---:|---:|---|
| `row` (width) | **2.12×** | ≥8 (1.14×) | wins the least — `REDUCE_ROW` is the library's cheapest datapath on BH (~36 ns per reduced tile) |
| `col` (height) | **3.54×** | ≥4 (1.20×) | the library's `REDUCE_COL` costs ~61 ns per reduced tile |
| `scalar` (both) | **4.57×** | ≥4 (1.24×) | wins the most (~97 ns per reduced tile in the library); also removes the library's `REDUCE_COL` DST/chunk limit |

```
  inline ÷ reduce_tile, median ns per reduce, one output tile (bf16 in, fp32 acc, single BH p150b core):
  reduced tiles →     1t      2t      4t      8t     16t     32t
  row   reduce_tile   230     271     347     490     780    1361
  row   inline        396     374     389     429     500     641     (0.58 → 2.12×;  wins ≥8t)
  col   reduce_tile   230     295     421     664    1154    2135
  col   inline        355     334     352     389     463     604     (0.65 → 3.54×;  wins ≥4t)
  scal  reduce_tile   275     374     573     958    1728    3269
  scal  inline        466     445     463     500     574     715     (0.59 → 4.57×;  wins ≥4t)
```

**Reading of the result:**
- **It generalizes to a full 2-D block, and the per-output loop is linear.** A multi-output block costs ≈ `out_tiles × the single-output cost` (see [`report_reduced_sweep.md`](report_reduced_sweep.md)); the reduce library's cost, by contrast, climbs with every input tile.
- **The crossover is dim-dependent** — the one caveat for a shared helper. The fast path pays a fixed ~335–470 ns (its 1–2 tile cost) plus ~8 ns per reduced tile, so it only wins once there are enough reduced tiles. On BH p150b the library's `REDUCE_ROW` is its cheapest datapath (~36 ns per reduced tile vs ~61 col and ~97 scalar), so **row needs the most tiles (8) and wins the least; col and scalar pay from 4**. The code's `dispatch` thresholds (row=4, col=8, scalar=8, one table for every arch) do not match that: on BH p150b `dispatch` runs the fast path for row at 4 reduced tiles, where it loses (0.89× one output, 0.74× for `(2, 4, 1)`), and keeps the library for col/scalar at 4, where the fast path would already win.
- **Accuracy: equal in fp32, better in bf16.** The SFPU collapses the 32 columns in fp32 internally before one output rounding, so the fast path's bf16 error is lower (e.g. `row` 3.3e-3 vs 5.8e-3, ~0.8 ULP vs 1.6 ULP @ `2×8`). Both are near-exact in fp32.
- **Takeaway:** for reducing a wide 2-D block, the per-output accumulate+SFPU-finalize loop is a strong fast path *and* sidesteps the `REDUCE_COL` DST/chunk limit — but it is a **dispatched fast path, not a replacement**: it loses below the (dim- and arch-dependent) crossover, wins least on row on BH p150b, and this microbench is compute-bound and single-core (most real reductions are data-movement-bound, where the compute delta won't show).

*Board scope:* the table above is BH p150b 11x10. On WH B0 n150 the dim ordering differs — the library's REDUCE_ROW
is the dearer datapath there (~109 vs ~90 ns per input tile), so at 32 reduced tiles row (2.09×) beats col (1.88×),
and every dim needs ~8 reduced tiles. See *When it helps* below.

## Beyond the bake-off — other `AccumulateViaAdd` capabilities (correctness-validated)
The same `accumulate + SFPU-finalize` datapath handles three further cases the test bench exercises. They are
**correctness** tests (matched against torch), not part of the perf table:

- **Partial (non-tile-aligned) row/col reduce.** When the reduce dimension isn't a tile multiple, the last
  reduce-dim tile is folded in with a **masked accumulating broadcast-mul** (a `0/1` mask tile: row-0 for row,
  col-0 for col), so the padding contributes `0`; the bulk stays pure `add_tiles` (fidelity-flat) and only the
  one partial tile is a mul, with the mean dividing by the true element count. Tests: `test_reduce_block_partial_{row,col}`;
  on-device cost of the masked tile in `test_reduce_block_partial_perf`.
- **Streaming (`WaitAndPopPerTile`).** Instead of a resident block, the reduce-dim tiles stream through DST in
  pairs — **DST itself is the accumulator** (`add_tiles(acc_to_dest)`), so only ~2 input tiles are resident at a
  time and the reduce dim can be arbitrarily large with no L1 bulk (contiguous row/scalar). Test: `test_reduce_block_streaming`.
- **Cross-call accumulate.** A large reduce split across several `reduce()` calls: a **raw** partial-sum tile per
  output lives in a CB and each later chunk folds it into the *same* pairwise `add_tiles` **natively** (no
  `binary_dest_reuse`) — by parity of the chunk's tile count (even → one `copy_tile` reload as the seed; odd →
  the accumulator is the last add's operand) — and the SFPU finalize runs only on the last chunk. The library
  reconfigures the unpacker data format around each accumulator read, so the accumulator CB keeps full fp32
  precision. Test: `test_reduce_block_accumulate` (`SUM`, `num_chunks` chunks ⇒ `num_chunks × sum`).

## Run the predefined sweep (regenerates the reports)
```bash
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_reduce_block.py
```
Writes [`report.md`](report.md) (the 2-D block comparison) and [`report_reduced_sweep.md`](report_reduced_sweep.md) (the crossover-vs-reduced-tiles sweep + the linearity check) when `REDBLK_REPORT` / `REDBLK_SWEEP_REPORT` point at them.

## Code
`program_descriptor_with_inline_kernels.py` — the inline fast kernel (per-output-tile accumulate with the per-dim input-subset map + SFPU finalize), the library kernel (`algo` selects `ReduceTile` vs `AccumulateViaAdd`), and the AVG scaler dataflow kernel; `dispatch` routes between the library paths per `(dim, reduced-tile-count)`.

## When it helps / when it does not
**Rule:** `accumulate_via_add` beats the library `reduce_tile` once each output tile has enough reduced tiles to
amortize its fixed accumulate/finalize; count reduced tiles **per output tile**, not block size. Crossover on
WH B0 n150: row 8, col 8, scalar ~4–8 (flat at 4); on BH p150b: **col 4, scalar 4, row 8** (0.74× at 4, a marginal
1.07× at 8, 1.57× at 16, 2.18× at 32).

| Regime (same definition on every board; 1 Tensix core, sharded L1, bf16 in, fp32 accumulation, HiFi4) | WH B0 n150 · 8×8 = 64 Tensix cores | BH p150b · 11×10 = 110 Tensix cores |
|---|---|---|
| **Helps:** 32 reduced tiles, row `(2, 32, 1)` (32 / 2 output tiles) | 6 977 → 3 343 ns **2.09×** | 2 541 → 1 167 ns **2.18×** |
| **Helps:** 32 reduced tiles, col `(32, 2, 1)` (32 / 2) | 5 766 → 3 070 ns **1.88×** | 4 159 → 1 087 ns **3.83×** |
| **Helps:** 32 reduced tiles, scalar `(4, 8, 1)` (32 / 1) | 5 868 → 1 930 ns **3.04×** | 3 270 → 734 ns **4.46×** |
| 16 reduced tiles, row `(2, 16, 1)` | 3 694 → 2 303 ns **1.60×** (probe) | 1 378 → 879 ns **1.57×** (probe) |
| 8 reduced tiles, col `(8, 2, 1)` | 1 792 → 1 499 ns **1.20×** (probe) | 1 210 → 669 ns **1.81×** (sweep) |
| **Helps (edge on BH):** 8 reduced tiles, row `(2, 8, 1)` (8 / 2) | 2 060 → 1 775 ns **1.16×** (probe) | 796 → 747 ns **1.07× — marginal gain** (sweep) |
| **Helps (BH):** 4 reduced tiles, col `(4, 2, 1)` (4 / 2) | 1 111 → 1 233 ns **0.90× — loses on WH** | 715 → 601 ns **1.19×** |
| **Edge (WH) / helps (BH):** 4 reduced tiles, scalar `(2, 2, 1)` (4 / 1) | 1 021 → 1 003 ns **1.02×**; re-measure: 1 002 → 846 ns **1.18×** | 573 → 480 ns **1.19× — gain on BH** (`measure` regime: verdict differs by arch) |
| **Does not help:** 4 reduced tiles, row `(2, 4, 1)` (4 / 2) | 1 240 → 1 523 ns **0.81×**; re-measure: 1 209 → 1 240 ns **0.98×** | 505 → 680 ns **0.74×** |
| **Does not help:** 2 reduced tiles, many outputs, row `(4, 2, 1)` (2 / 4) | 1 307 → 2 569 ns **0.51×**; re-measure: 1 287 → 1 868 ns **0.69×** | 527 → 1 148 ns **0.46×** |
| **Does not help:** 2 reduced tiles, col `(2, 2, 1)` (2 / 2) | not measured | 468 → 567 ns **0.83×** (probe) |
| **Does not help:** 2 reduced tiles, scalar `(2, 1, 1)` (2 / 1) | not measured | 374 → 461 ns **0.81×** (probe) |
| **Boundary** (reduced tiles per output tile) | row 8 · col 8 · scalar ~4–8 | **row 8** (marginal; 1.57× at 16) · **col 4** · **scalar 4** |

**Why the boards differ:** the library's cost per input tile is ~109 ns (row) / ~90 ns (col) on WH B0 n150 but
~40 ns / ~65 ns on BH p150b (`reduce_tile` ns at 32 reduced tiles ÷ 64 input tiles) — BH's REDUCE_ROW is the cheap
datapath, the reverse of WH. With `accumulate_via_add`'s `add_tiles` path also much cheaper on BH p150b (the same
FPU add-into-DEST speed-up seen in `reduce_accumulate` and `row_reduce_accumulate`), col and scalar pay from 4
reduced tiles while row needs 8 (and pays clearly only from 16).

- **Helps (>= ~8 reduced tiles per output tile on WH B0 n150; col/scalar >= 4 on BH p150b):** the library pays its matmul-reduce datapath for every input tile while `accumulate_via_add` pays a cheap `add_tiles` per tile plus one SFPU finalize per output tile, so the gap scales with reduced tiles (WH B0 n150: row 8 tiles 1.16x, 16 tiles 1.60x, 32 tiles 2.09x; col 8 tiles 1.20x).
- **Does not help (< ~8 reduced tiles):** each output tile pays the fixed accumulate/finalize cost (~600-700 ns per output tile for row on WH B0 n150, ~290-340 ns on BH p150b), which with several output tiles and only 2-4 reduced tiles each is far above the library's cost. The count that matters is reduced tiles per output tile, not the total block size: `(4, 2, 1)` has 8 input tiles but only 2 reduced per output and is 0.51x (0.46x on BH p150b).
- **WH B0 n150 vs the code's dispatch thresholds:** WH B0 crossovers agree with the existing dispatch thresholds (row 4-8, col 8, scalar ~4-8), e.g. row at 4 reduced tiles is still 0.81x on WH, so the README's "row wins >= 4t" is the dispatch-with-init threshold, not a measured win at exactly 4 tiles on WH. `accumulate_via_add_inline` is within ~2-4% of `accumulate_via_add` in all cases (2.11x / 1.90x / 3.12x at 32 tiles).
- **BH p150b does not match those thresholds:** row 4 is a loss (0.74x), row 8 a marginal gain (1.07x) and col 4 already pays (1.19x), so a per-arch dispatch would use row 8, col 4, scalar 4 on BH p150b. `inline` is ~2-3 % faster than `accumulate_via_add` (2.21x / 3.89x / 4.57x at 32 tiles).

*How measured:* WH B0 n150 rows — `test_reduce_block_regimes` (single Tensix core, sharded L1, bf16 input, fp32
accumulation, HiFi4, 200 in-kernel iters, 11 interleaved trials per variant, median (min-max in `report.md`);
baseline = `reduce_tile`, lever = `accumulate_via_add` (the library opt-in); speedup = baseline_ns / lever_ns);
`(probe)` rows are single exploratory runs. BH p150b rows — the same regimes test (3 passes; every speedup identical
to ±0.001x across them), the device_perf sweep, and for the `(probe)` rows one 11-trial interleaved run of the same
variants, all on BH p150b 11x10 = 110 Tensix cores, `bh-50-special-adamjanovic-for-reservation-188663`, 1350 MHz
(details in `report.md`; the fidelity × dim × reduced-tiles sweep on that board is in
[`perf_fidelity_sweep.md`](perf_fidelity_sweep.md)).
WH B0 n150 re-measure: 20 passes of `test_reduce_block_regimes`, `bgd-lab-22-special-adamjanovic-for-reservation-169096`.
The three small-block rows moved by more than 10%, mostly through a faster `accumulate_via_add` (e.g. `(4, 2, 1)`
lever 2 569 → 1 868 ns); verdicts are unchanged (row at 2 and 4 reduced tiles still loses, scalar at 4 is a
`measure` regime). The test carries both numbers as a range; rows within 10% kept their first-pass values.
Reproduce: `scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_reduce_block.py::test_reduce_block_regimes`
(same regimes on any board; each regime asserts against a bound derived from the speedup measured on the running
arch by `perf_test_utils.regime_bound`, with one confirmation pass; an arch with no measured number and `measure`
regimes only log).
