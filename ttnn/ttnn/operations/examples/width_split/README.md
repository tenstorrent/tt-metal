# width_split — filling the grid on a wide, short tensor

**Problem type:** grid not filled  ·  **Concept(s):** work distribution — splitting along width vs. height; for a per-row reduction, the cross-core combine that split costs (and, on `Layout::ROW_MAJOR` sticks, the k-fold DRAM transfer count of splitting each stick)
**First profiled on:** `bgd-lab-16-special-dstoiljkovic-for-reservation-44175` · WH B0 · 8×8=64 grid · 2026-07-24 · `6f13238bd69`
**Measured on:** WH B0 n150 (`bgd-lab-16-special-dstoiljkovic-for-reservation-44175`: original sweep; regimes pass) · BH p150b 11x10 = 110 Tensix cores (`bh-50-special-adamjanovic-for-reservation-188663`, 1350 MHz: every BH number, elementwise and reduce cases) · reduce regimes and sweeps: WH B0 n150 (`bgd-lab-22-special-adamjanovic-for-reservation-169096`)

> Reading order: [`../master.md`](../master.md) → **this file** → run the CLI, and read the code only if you need to.

## The problem
You have a **wide, short** tensor — few tile-rows, many tile-columns (extreme case: a single
tile-row tall, e.g. `[32, 8192]`). The obvious way to spread a tile op over the grid is to give
each core some tile-**rows**. But a one-tile-row-tall tensor has exactly one row to hand out, so
*one* core does all the work and the other 63 sit idle. The op then runs at single-core speed no
matter how wide the tensor is — and wide-short tensors are common (folded activations, flat feature
maps). The fix is to distribute along the **width** instead.

## What this isolates — and how
- **Concept:** work distribution — parallelizing a wide-short tensor along its **width**
  (tile-columns) instead of its height (tile-rows).
- **Isolation setup:** *work distribution / multi-core grid* — compute is a trivial per-tile op
  (one relu), inputs and outputs are interleaved DRAM, and the tensor is fixed at **one tile-row
  tall (H=32)**. The reader/compute/writer kernels are byte-identical across variants; only the
  per-core `(start_page, num_pages)` — and therefore how many cores run — changes. So the measured
  delta is purely *how the Wt tiles are spread across cores*, nothing else.
- **Why it's kernel-level:** how you assign work-units to cores (the core grid + per-core runtime
  args) is a decision the kernel/program author makes, not a model choice.

## The methods being compared
| Variant | What it does | Why it should differ |
|---|---|---|
| `single_core` *(baseline)* | all `Wt` tiles on ONE core | what a tile-row split degenerates to for a 1-tile-row tensor — no width parallelism, runs serially |
| `width_split` | the `Wt` tiles spread contiguously across `min(Wt, grid)` cores (each core owns a `WT_CHUNK`-bounded column range) | fills the whole compute grid; per-core work drops to `Wt / cores`, so it should be ~`cores`× faster until the grid saturates |
| `row_split_reduce` *(baseline, reduce case)* | `y = x − mean_W(x)` per row; whole tile-rows per Tensix core over `min(R_t, grid)` Tensix cores | no cross-core traffic; but only `R_t` Tensix cores work, each serially over `Wt` tiles |
| `width_split_reduce` | each tile-row split into `k` slices of `Wt/k` tiles over a group of `k` neighbouring Tensix cores; the group exchanges 1-tile partials once per row (symmetric all-gather), then each member subtracts the mean from its own slice | `k`× more Tensix cores and `k`× less work each, minus one combine round per row (~0.5 µs at `k = 2`, growing with `k`) |
| `row_split_reduce` / `width_split_reduce` *(`Layout::ROW_MAJOR` input/output)* | pages are sticks of `W` bf16 datums (2·W bytes); each Tensix core reads its 2·W/k byte piece of each of a tile-row's 32 sticks, tilizes, reduces/combines/applies, untilizes, writes 32 pieces back | as above, but a Tensix core still issues 32 reads + 32 writes per tile-row at any `k`: the split multiplies the grid's DRAM transfer count by `k` and shrinks each transfer by `k` |

## Measured result (WH B0, 64-core grid, bf16, H=32)
| W | Wt | single_core (ns) | width_split (ns) | cores | speedup |
|--:|--:|--:|--:|--:|--:|
| 32 | 1 | 1817 | 1822 | 1 | **1.00×** (nothing to split) |
| 256 | 8 | 4292 | 1919 | 8 | **2.24×** |
| 1024 | 32 | 9613 | 2263 | 32 | **4.25×** |
| 2048 | 64 | 16655 | 2666 | 64 | **6.25×** |
| 4096 | 128 | 30885 | 4203 | 64 | **7.35×** |
| 8192 | 256 | 59261 | 7637 | 64 | **7.76×** |

**On WH B0 n150 the crossover is at `Wt=2`–`3`:** with a single tile-column there's nothing to spread, so
`width_split` correctly matches the baseline (both use 1 Tensix core); at `Wt=2` it is still flat on WH B0 (0.89–0.99×),
while on BH p150b `Wt=2` already gains 1.19–1.20× (see [When it helps / when it does not](#when-it-helps--when-it-does-not)). From `Wt=8` up it scales with the grid — the
speedup tracks the number of cores it can fill (8→2.24×, 32→4.25×, 64→6.25×) — and past the 64-core
saturation point the gap keeps widening because `single_core` grows linearly with width while
`width_split` grows at 1/64 the rate. Full table + method in [`report.md`](report.md).

## CLI — measure your own widths
```bash
python -m ttnn.operations.examples.width_split [--widths 32,256,1024,2048,4096,8192]
                                               [--variant all|single_core|width_split]
                                               [--dtype bfloat16|float32|bfloat8_b]
                                               [--iters K] [--trials N]
```
`H` is fixed at 32 (one tile-row — the wide-short case); only the width sweeps. `--iters 1` measures
per-launch latency; large `--iters` measures steady-state throughput.

Reduce case (per-row mean subtracted from the row):
```bash
python -m ttnn.operations.examples.width_split --reduce [--rows 1,16,64,128] [--wts 4,8,16,32,64]
                                               [--ks 1,2,4,8,16,32,64] [--max-oversub 2]
                                               [--iters K] [--trials N]
```
Add `--layout row_major` for the same op on `Layout::ROW_MAJOR` sticks (defaults `--rows 1,4,16,47,64,128
--wts 2,4,8,16,32,64 --ks 1,2,4`; the table adds stick bytes, piece bytes per DRAM transfer, the transfer count
and transfers per second).
`--rows` is the tile-row count `R_t`, `--wts` the tile-columns `Wt`, `--ks` the split factors (a `k` is
kept when it divides `Wt`, `k` ≤ the grid's Tensix cores, `R_t · k ≤ max-oversub × grid` and its circular buffers fit
the 900 KiB = 921 600 B per-Tensix-core L1 budget that `validate_reduce` enforces; a `Wt` whose `k = 1` baseline does
not fit is skipped). The reduce sweeps are opt-in: `--reduce` sets `WS_SWEEPS=1`; run the tests directly with
`EXAMPLES_SWEEPS=1 scripts/run_safe_pytest.sh ...`. The table prints Tensix cores, tiles per
slice, ns, DRAM GB/s (input + output bytes ÷ time) and the speedup vs `k = 1`.

## Takeaway for your own kernels
If a tensor is **wider than it is tall in tiles** (`Wt > nt_h`, and especially `nt_h` small), do not
split work by tile-rows — you will strand it on `nt_h` cores. Split along the width (assign each
core a contiguous tile-column range, capped by a `WT_CHUNK` constant so per-core L1 stays bounded)
so the whole grid runs in parallel. The benefit grows with width, up to ~grid× at saturation; it
does not pay for `Wt ≤ 2` tiles on WH B0 n150 and for `Wt = 1` tile on BH p150b (see below — the earlier
WH claim of "only `Wt ≤ 1`" was corrected by measurement there, and holds on BH p150b).
**If the op reduces along the row** (norm, softmax, centering), the split also costs a per-row combine
between the Tensix cores sharing the row: it pays only while the tile-rows leave most of the grid idle and
each slice keeps ≥ 4 tiles — see [Reduce case](#reduce-case--when-the-row-needs-a-cross-core-combine).
On **`Layout::ROW_MAJOR` sticks** the split also cuts every stick into `k` smaller DRAM transfers without
reducing any Tensix core's transfer count; it needs ≥ 1–2 KB sticks, and once the tile-rows cover ~half the grid it
loses with pieces ≤ 512 B (0.39–0.94×) and gains at most 1.19× with 1–2 KB pieces — see [ROW_MAJOR](#reduce-case-on-row_major-sticks--splitting-a-stick-multiplies-the-transfers).

## When it helps / when it does not
**Rule:** split along the width once the single Tensix core's baseline work is more than the launch floor can
hide — from **Wt ≥ 3 tiles on WH B0 n150** and from **Wt ≥ 2 tiles on BH p150b**; at Wt = 1 tile there is nothing
to split on either board. bf16, H = 32 (one tile-row), interleaved DRAM (`TensorMemoryLayout::INTERLEAVED`) in
and out; baseline = `single_core`, lever = `width_split` (1 tile per Tensix core up to the grid).

| Regime (same definition on every board) | WH B0 n150 · 8×8 = 64 Tensix cores | BH p150b · 11×10 = 110 Tensix cores |
|---|---|---|
| **Helps:** Wt = 64 tiles → 64 Tensix cores × 1 tile `[32, 2048]` | 16 832 → 2 720 ns **6.19×** | 11 095 → 1 465 ns **7.47–7.60×** |
| **Does not help:** Wt = 2 tiles → 2 Tensix cores × 1 tile `[32, 64]` | 2 076 → 2 105 ns **0.99×** (runs 0.89–0.99×) | 1 237 → 1 034 ns **1.19–1.20× — helps on BH** |
| **Does not help:** Wt = 1 tile, both variants on 1 Tensix core `[32, 32]` | 1 824 → 1 828 ns **1.00×** | 1 032 → 1 026 ns **1.00–1.01×** |
| Sweep: Wt = 3 tiles `[32, 96]` | 2 513 → 1 934 ns **1.30×** | 1 455 → 1 053 ns **1.38×** |
| Sweep: Wt = 4 tiles `[32, 128]` | 2 873 → 1 966 ns **1.46×** | 1 655 → 1 073 ns **1.54×** |
| Sweep: Wt = 8 tiles `[32, 256]` | 4 305 → 1 932 ns **2.23×** | 2 494 → 1 143 ns **2.18×** |
| Sweep: Wt = 32 tiles `[32, 1024]` | 9 613 → 2 263 ns **4.25×** | 6 169 → 1 238 ns **4.98×** |
| Sweep: Wt = 128 tiles `[32, 4096]` | 64 Tensix cores × 2 tiles: 30 885 → 4 203 ns **7.35×** | 110 Tensix cores (1–2 tiles each): 20 893 → 1 882 ns **11.10×** |
| Sweep: Wt = 256 tiles `[32, 8192]` | 64 Tensix cores × 4 tiles: 59 261 → 7 637 ns **7.76×** | 110 Tensix cores (2–3 tiles each): 40 539 → 2 995 ns **13.54×** |
| **Boundary** | Wt ≈ 3 tiles | Wt = 2 tiles |

**Why the boards differ:**
- **Launch floor.** A 1-tile launch costs ~1.8 µs on WH B0 n150 and ~1.0 µs on BH p150b (AICLK 1000 vs
  1350 MHz). The second tile adds ~280 ns to `single_core` on WH B0 and ~200 ns on BH p150b; on WH B0 the
  second Tensix core's own startup cancels that saving, on BH p150b it does not, so the split pays one
  tile earlier.
- **Grid size.** Past Wt = 64 tiles WH B0 n150 has no more Tensix cores and each one takes 2–4 tiles (7.35–7.76×),
  while BH p150b spreads up to 110 Tensix cores and keeps scaling (11.10× at Wt = 128 tiles, 13.54× at 256 tiles).

- **Helps:** `single_core` reads, relus and writes every tile serially (~235 ns per tile on WH B0 n150,
  ~160 ns on BH p150b, on top of the launch floor), while `width_split` gives every Tensix core one tile, so
  the device time collapses to about one tile's round trip plus the launch floor.
- **Does not help (WH B0 n150, Wt = 2 tiles):** the single Tensix core moves both tiles in **one** 8-tile read
  block (one NoC barrier), ~2.1 µs of which ~1.8 µs is the launch floor; a second Tensix core cannot shorten
  that floor and only adds its own startup, so the split is flat to ~10% slower.
- **Limitation:** the example's API fixes H at one tile-row (`nt_h = 1`), so the "tile-row split vs width
  split as `nt_h` grows toward `Wt`" crossover cannot be measured here; the portable rule is about **tiles per
  Tensix core**: the split pays once the busiest Tensix core's baseline work is ≳3 tiles above the launch
  floor on WH B0 n150, ≳2 tiles on BH p150b.

*How measured:* `DEVICE KERNEL DURATION [ns]`, baseline → lever.
- **WH B0 n150:** Wt = 64 and Wt = 2 tiles from `test_width_split_regimes` (median of 12 trials
  per variant, a trial = mean of 5 launches, variants interleaved);
  Wt = 1, 3, 4, 8 tiles from the same session's `test_width_split_device_perf` crossover sweep, Wt = 32, 128,
  256 tiles from the original sweep on `bgd-lab-16-…` (mean of 20 launches each; [`report.md`](report.md)).
- **BH p150b 11x10 = 110 Tensix cores:** Wt = 64, 2 and 1 tiles from `test_width_split_regimes` (same method;
  medians of the middle run, speedups min–max over 3 runs); Wt = 3, 4 tiles from `test_width_split_device_perf`
  with `WS_WIDTHS=32,64,96,128,256`, Wt = 8, 32, 128, 256 tiles from its default sweep (mean of 20 launches).
  `bh-50-special-adamjanovic-for-reservation-188663`, 1350 MHz.

Reproduce: `scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_width_split.py::test_width_split_regimes`
(same regimes on any board; each asserts against the bound `perf_test_utils.regime_bound` derives from the
number measured on that architecture, an architecture without a measured number only logs, `measure` regimes
only log; the `R_t = 64` reduce regimes skip on a grid where both variants land on the same Tensix-core count).


## Reduce case — when the row needs a cross-core combine

The elementwise numbers above are the best case: a width split costs nothing because no tile needs
another Tensix core's data. A **per-row reduction followed by a per-row apply** (a norm, a softmax, a
centering) is different: the `k` Tensix cores that share a tile-row each hold only a partial, so every row
pays a **combine round** before any of them can apply the result. This case measures that trade.

**The op:** `y = x − mean_W(x)` per row, bf16 `Layout::TILE`, `TensorMemoryLayout::INTERLEAVED` DRAM in
and out, shape `[32·R_t, 32·Wt]`. Compute is one HiFi4 `REDUCE_ROW` (scaler `1/W`, fp32 DST) per tile and one
`sub_tiles_bcast_cols` per tile; the slice stays in its CB between the two (no DRAM re-read). Same three
kernels for both variants (`kernels/ws_reduce_*.cpp`); `k` is a runtime arg and `k = 1` skips the combine.

**The combine (what was chosen and why):**
- **Symmetric all-gather, one round.** Member `q` of a `k`-member group writes its partial into slot `q`
  of every member's gather CB (its own included) and bumps every member's semaphore; each member waits for
  `k` arrivals, sums the `k` slots in member order, and applies. No root, no second (send-the-result-back)
  round; for `k = 2` it is a plain swap. Every member sums the same tiles in the same order, so all slices
  of a row subtract a bit-identical mean.
- **Partials as small as the tile format allows.** A `REDUCE_ROW` result is column 0 of the tile, which
  lives in faces 0 and 2; only those two 16×16 faces are sent (**2 writes × 512 B = 1 KB** per partial per
  member, half the 2048 B bf16 tile). Each member ingests `k` partials, so bytes per partial matter once `k`
  is large.
- **Signal after a write barrier, not a flush.** The partials are acknowledged (`noc_async_write_barrier()`)
  before the semaphore increments. Signalling after a flush (`noc_async_writes_flushed()`: writes left
  this Tensix core) looked sufficient — data and increment go to the same destination on the same NoC —
  but it is not: with the flush, a Blackhole sweep intermittently returned wrong row means in its
  `R_t = 16, Wt = 64, k = 16` cell (a cell this 110-Tensix-core grid's sweep no longer runs), and never when
  that cell was launched alone. With the barrier it has not recurred.
- **Sum in pairs with the FPU accumulating into DST** (`add_tiles` with `acc_to_dest`). A dest-reuse add
  moves the running sum DST → SrcA every step and truncates it to SrcA's 19-bit format: a bias of ~1 ulp per
  add that reached 0.07 absolute error at `k = 32`.
- Groups are `k` consecutive Tensix cores in row-major grid order (neighbours; a few groups wrap a grid row).

### Measured (BH p150b, 11×10 = 110 Tensix cores, bf16, mean of 20 launches)

Speedup of `width_split_reduce` over `row_split_reduce` (`k = 1`); in brackets: Tensix cores, tiles per slice.

| R_t (tile-rows) | Wt | `k = 1` ns (Tensix cores) | k = 2 | k = 4 | k = 8 | k = 16 | k = 32 | k = 64 |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 4 | 2 022 (1) | 0.86× (2, 2) | 0.82× (4, 1) | | | | |
| 1 | 8 | 2 924 (1) | 1.11× (2, 4) | **1.12×** (4, 2) | 0.94× (8, 1) | | | |
| 1 | 16 | 4 733 (1) | 1.33× (2, 8) | **1.64×** (4, 4) | 1.42× (8, 2) | 0.91× (16, 1) | | |
| 1 | 32 | 8 316 (1) | 1.56× (2, 16) | 2.16× (4, 8) | **2.31×** (8, 4) | 1.55× (16, 2) | 0.90× (32, 1) | |
| 1 | 64 | 15 478 (1) | 1.72× (2, 32) | 2.74× (4, 16) | **3.36×** (8, 8) | 2.72× (16, 4) | 1.63× (32, 2) | 0.86× (64, 1) |
| 16 | 4 | 2 392 (16) | 0.88× (32, 2) | 0.84× (64, 1) | | | | |
| 16 | 8 | 3 454 (16) | **1.04×** (32, 4) | 0.99× (64, 2) | 0.57× (104, 1)¹ | | | |
| 16 | 16 | 5 515 (16) | 1.13× (32, 8) | **1.14×** (64, 4) | 0.85× (104, 2)¹ | | | |
| 16 | 32 | 9 359 (16) | **1.17×** (32, 16) | 1.17× (64, 8) | 1.08× (104, 4)¹ | | | |
| 16 | 64 | 17 401 (16) | 1.25× (32, 32) | 1.23× (64, 16) | **1.26×** (104, 8)¹ | | | |
| 64 | 4 | 3 826 (64) | 0.77× (110, 2)¹ | | | | | |
| 64 | 8 | 6 464 (64) | 0.81× (110, 4)¹ | | | | | |
| 64 | 16 | 12 800 (64) | 0.95× (110, 8)¹ | | | | | |
| 64 | 32 | 25 115 (64) | 1.04× (110, 16)¹ | | | | | |
| 64 | 64 | 49 452 (64) | 1.08× (110, 32)¹ | | | | | |
| 128 | 4 / 8 / 16 / 32 / 64 | 6 561 / 12 962 / 23 422 / 45 337 / 86 372 (110, 18 of them take 2 tile-rows) | not run (`R_t · k` > 2 × 110) | | | | | |

¹ `R_t · k` > 110, so fewer groups than tile-rows: some groups process 2 tile-rows in turn (2 combines per
Tensix core). At `R_t = 64, k = 2`: 55 groups on 110 Tensix cores, 9 of them take 2 tile-rows.

**Combine cost, isolated** (same 4 tiles per Tensix core, so the extra time is the combine):
`k = 1, Wt = 4` 2 022 ns → `k = 2, Wt = 8` 2 636 ns (**+0.61 µs**) → `k = 4, Wt = 16` 2 882 ns (+0.86 µs) →
`k = 8, Wt = 32` 3 599 ns (+1.58 µs) → `k = 16, Wt = 64` 5 683 ns (+3.66 µs). With 1-tile slices a launch takes
~9.2 µs at `k = 32` and ~18 µs at `k = 64`: every member receives `k` partials.

**DRAM rate of the baseline** (input + output bytes ÷ time): 8–17 GB/s at `R_t = 1`, 110–241 GB/s at
`R_t = 16`, **274–339 GB/s at `R_t = 64`** (64 of 110 Tensix cores), 320–389 GB/s at `R_t = 128` (all 110) —
against ~420–435 GB/s read + write that `double_buffer` reaches on this board.

### When it helps / when it does not (reduce case)

**Rule:** split a row-reduction across `k` Tensix cores when (a) the tile-rows leave most of the grid idle
(the baseline's DRAM rate well below the board's ceiling; here `R_t` ≤ ~1/16–1/8 of the grid) and (b) the work each
Tensix core sheds, (Wt − Wt/k) × t_tile, beats the combine C(k) = T(k, Wt) − T(1, Wt/k). Both terms depend on the
board and on your combine, so measure them on your op and sweep k. This example's values:

| | t_tile (reduce + apply + DRAM round trip) | C(k) at k = 2 / 4 / 8 / 16 | best k at R_t = 1 | tiles per slice at the best k |
|---|---|---|---|---|
| WH B0 n150 | ≈ 360 ns | ≈ 0.9 / 1.3 / 3.0 / 7 µs | 4 up to Wt = 32, 8 from Wt = 64 | 8–16 |
| BH p150b | ≈ 225 ns | ≈ 0.6 / 0.9 / 1.6 / 3.7 µs | 4 at Wt = 16, 8 from Wt = 32 (and at `R_t = 4`, Wt = 128) | 4–16 |

On both boards a 1-tile slice always loses and Wt = 4 never pays. A cheaper combine than this example's one-round
all-gather moves the best k up.

| Regime (BH p150b, 110 Tensix cores) | row_split_reduce → width_split_reduce | speedup |
|---|---|--:|
| **Helps:** `R_t = 1, Wt = 32, k = 8` (1 → 8 Tensix cores, 4 tiles per slice) | 8 400 → 3 712 ns | **2.26×** |
| Helps (sweep): `R_t = 1, Wt = 64, k = 8` (8 tiles per slice) | 15 478 → 4 602 ns | 3.36× |
| Helps, little: `R_t = 16, Wt = 64, k = 2` (16 → 32 Tensix cores) | 17 401 → 13 901 ns | 1.25× |
| **Does not help:** `R_t = 64, Wt = 16, k = 2` (64 → 110 Tensix cores, 8 tiles per slice) | 12 830 → 13 669 ns | **0.93–0.94×** |
| **Does not help:** `R_t = 64, Wt = 8, k = 2` (64 → 110 Tensix cores, 4 tiles per slice) | 6 487 → 8 079 ns | **0.80×** |
| Does not help: `Wt = 4`, any `R_t`, any `k` | e.g. `R_t = 1, k = 2` 2 022 → 2 343 ns | 0.77–0.88× |
| Does not help: 1-tile slices (`k = Wt`) | e.g. `R_t = 1, Wt = 32, k = 32` 8 316 → 9 246 ns | 0.57–0.94× |

The `R_t = 64, Wt = 8, k = 2` regime (`reduce_measure_rt64_wt8_k2`) is a clear loss on this board, not an edge
case: k = 2 needs 128 Tensix cores for one tile-row per group, so on 110 the busiest Tensix cores run two
tile-rows of 4 tiles — the baseline's 8 tiles — plus two combines. Its BH kind is `does_not_help`.

**WH B0 n150 (8×8 = 64 Tensix cores):** `R_t = 1, Wt = 32, k = 8` 14 186 → 7 055 ns **1.99–2.03×** (with the
barrier; regime test). The WH sweep ([`report_wh_n150.md`](report_wh_n150.md)) has the same shape with the
boundaries moved: at `R_t = 1` the best k is 4 up to Wt = 32 (2.10× at Wt = 32) and 8 from Wt = 64 (2.96×; Wt = 128
4.19×); `R_t = 4, Wt = 128, k = 8` 2.84×; `R_t = 16` (¼ of this grid) 0.90–1.23×; `R_t = 64` 1.00–1.06×; Wt = 4
0.89–0.96×; 1-tile slices 0.42–0.90×. The combine, T(k, Wt) − T(1, Wt/k), costs ≈ 0.9 / 1.3 / 3.0 / 7 µs at
k = 2 / 4 / 8 / 16 (BH ≈ 0.6 / 0.9 / 1.6 / 3.7 µs), against ≈ 360 ns per tile of work saved (BH ≈ 225 ns), which is
why WH's best k keeps more tiles per slice (8–16) than BH's (4–16).

- **Why it helps at `R_t = 1`:** one Tensix core streams the whole row at ~225 ns per tile (reduce + apply +
  DRAM round trip); `k` Tensix cores each stream `Wt/k` tiles and add one ~0.6–1.6 µs combine.
- **Why it does not help once the tile-rows occupy over half the grid:** at `R_t = 64` the 64 baseline Tensix
  cores already move 274–339 GB/s, and k = 2 cannot double them on 110 Tensix cores: 9 of the 55 groups run two
  tile-rows, so the busiest Tensix core keeps the baseline's tiles and adds two combines. It loses at 4–8 tiles
  per slice (0.77–0.95×); at 16–32 tiles per slice the extra Tensix cores pull a little more DRAM bandwidth
  (1.04–1.08×).
- **Why small slices and large `k` lose:** the combine grows with `k` (each member sends and receives `k`
  partials) while the per-core work it saves shrinks to a tile or two.
- **If your combine is heavier** (a root that sums and sends the result back = two rounds, a full write
  barrier per signal, whole-tile partials) the break-even moves to larger slices: measure your per-row
  combine as `T(k, Wt) − T(1, Wt/k)` (same tiles per Tensix core) and compare it with the per-core time saved.
- **On `Layout::ROW_MAJOR` sticks** the split also multiplies the DRAM transfer count by `k`: see
  [the next section](#reduce-case-on-row_major-sticks--splitting-a-stick-multiplies-the-transfers).

*How measured:* `DEVICE KERNEL DURATION [ns]`. Sweep: `test_width_split_reduce_device_perf` (`EXAMPLES_SWEEPS=1`),
mean of 20 launches per cell after 5 warmup launches. Regimes: `test_width_split_regimes` (12 trials per variant
interleaved, a trial = mean of 5 launches, medians of the middle run; speedups min–max over 3 runs).
`bh-50-special-adamjanovic-for-reservation-188663`, BH p150b 11x10 = 110 Tensix cores, 1350 MHz. Full table in
[`report.md`](report.md).
WH B0 n150 row: 20 passes of `test_width_split_regimes` (min–max of the per-pass medians), `bgd-lab-22-special-adamjanovic-for-reservation-169096`.

Reproduce:
`scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_width_split.py::test_width_split_regimes`

## Reduce case on ROW_MAJOR sticks — splitting a stick multiplies the transfers

Same op, same variants (`row_split_reduce` / `width_split_reduce`), same combine, but the input and output are bf16 `Layout::ROW_MAJOR`,
`TensorMemoryLayout::INTERLEAVED` DRAM: one page = one **stick** of `W` datums = 2·W bytes. Per tile-row a
Tensix core reads its piece of each of the 32 sticks (**32 reads of 2·W/k bytes**, one barrier), tilizes the
`Wt/k`-tile slice, reduces / combines / applies as above, untilizes, and writes 32 pieces back. Kernels:
`kernels/ws_reduce_*.cpp` built with `WS_ROW_MAJOR` (the slice width is a compile-time define for the
tilize / untilize helpers).

What changes against the TILE case — the cost side of the same "does the width split pay" question:
- **A Tensix core's transfer count does not shrink with `k`**: 32 + 32 per tile-row at any `k`; only the
  bytes per transfer do. With a tile page, halving the slice halves the reads.
- **The grid's transfer count grows `k`-fold**, and each small DRAM transfer costs the grid ~1.1 ns (BH p150b):
  pieces below ~450 B are count-bound, not byte-bound, against the ~420–435 GB/s DRAM ceiling.

### Measured (BH p150b, 11×10 = 110 Tensix cores, bf16, mean of 20 launches)

Speedup of `width_split_reduce` over `row_split_reduce` (`k = 1`), k = 2 · k = 4; bytes per DRAM transfer in brackets.

| R_t (tile-rows) | W = 256 (512 B sticks) | W = 512 (1 KB) | W = 1 024 (2 KB) | W = 2 048 (4 KB) |
|--:|---|---|---|---|
| 1 | k=2 0.99× (256 B) · k=4 0.99× | k=2 1.06× (512 B) · k=4 1.12× (256 B) | k=2 1.20× · k=4 1.35× | 12 530 ns → k=2 1.51× · **k=4 1.89×** (1 KB) |
| 4 | 0.98× · 0.98× | 1.05× · 1.11× | 1.20× · 1.34× | 1.40× · 1.74× |
| 16 | 0.89× · 0.67× | 1.00× · 0.86× | 1.14× · 1.27× (512 B) | 1.23× · 1.50× |
| 47 | **0.74×** (94 Tensix cores) · 0.44×¹ | 0.94× · 0.63×¹ | 1.15× (1 KB) · 0.94×¹ | 1.13× (2 KB) · 1.19×¹ (1 KB) |
| 64 | 8 093 → 13 097 ns **0.62×** (64 → 110 Tensix cores)¹ · not run | 0.80×¹ | 0.99×¹ | 1.10×¹ (2 KB) |
| 128 | baseline only (110 Tensix cores): 15 088 ns | 23 639 ns | 44 029 ns | 90 157 ns |

¹ `R_t · k` > 110: some groups process 2 tile-rows in turn (k = 4 at `R_t = 47`: 27 groups on 108 Tensix cores;
k = 2 at `R_t = 64`: 55 groups on 110). `R_t · k` > 2 × 110 is not run.

128 and 256 B sticks (W = 64, 128) lose at every `R_t` and `k` (0.39–0.92×). The field shapes `2048 × 256`
(R_t = 64) and `4 × 8 × 47 × 256` (R_t = 47, 512 B sticks): **k = 2 is 1.62× and 1.35× slower**.

**Transfer cost, isolated** (BH p150b): bytes held constant and one tile-row per Tensix core, `R_t = 47`, k = 1 → 2
(47 → 94 Tensix cores, 3 008 → 6 016 transfers): `W = 64` 5 456 → 8 900 ns, `W = 128` 5 776 → 8 961 ns (+1.14 and
+1.06 ns per added transfer). Per Tensix core, `R_t = 1, W = 256`: k = 1 / 2 / 4 = 4 823 / 4 896 / 4 870 ns although
its tiles drop 8 → 4 → 2.

### When it helps / when it does not (ROW_MAJOR)

**Rule:** split a stick only where the TILE rule already allows a split (the tile-rows leave most of the grid
idle) **and** the sticks are long enough that the tilize / reduce / untilize work each Tensix core sheds beats the
k-fold transfer count plus the combine. Measured boundaries, same direction on both boards:

| | pays from | loses |
|---|---|---|
| WH B0 n150 (64 Tensix cores) | 1 KB sticks at R_t ≤ 4 (1.15–1.27×; 4 KB 2.08–2.39×); 1 KB at R_t = 16 (1.14–1.18×), 4 KB 1.56× | sticks ≤ 256 B at any R_t (0.93–0.98×); R_t = 47 (¾ of the grid) with ≤ 512 B sticks (0.65–0.88×) |
| BH p150b (110 Tensix cores) | 1 KB sticks at R_t ≤ 4 (1.05–1.12×; 4 KB 1.40–1.89×); 2 KB at R_t = 16 (1.14–1.27×; 4 KB 1.23–1.50×); 1–2 KB pieces at R_t = 47 (1.13–1.19×) | sticks ≤ 512 B at any R_t (0.39–0.99×); R_t ≥ 47 (~half the grid) with pieces ≤ 512 B (0.39–0.94×); R_t = 64, k = 2 below 4 KB sticks (0.53–0.99×) |

| Regime (BH p150b, 110 Tensix cores) | row_split_reduce → width_split_reduce | speedup |
|---|---|--:|
| **Helps:** `R_t = 1, W = 2 048, k = 4` (4 KB sticks, 1 KB pieces, 1 → 4 Tensix cores) | 12 670 → 6 753 ns | **1.87–1.88×** |
| **Does not help:** `R_t = 64, W = 256, k = 2` (512 B sticks, 256 B pieces, 64 → 110 Tensix cores) | 8 129 → 13 227 ns | **0.61×** |
| Edge: `R_t = 64, W = 2 048, k = 2` (2 KB pieces) | 48 776 → 44 854 ns | 1.09× |

**WH B0 n150 (8×8 = 64 Tensix cores):** `R_t = 1, W = 2 048, k = 4` 31 682 → 13 196 ns **2.39–2.41×** (with the
barrier), more than on BH p150b: the WH baseline is 2.5× the BH one (31.7 vs 12.7 µs), the split variant 2.0×
(13.2 vs 6.8 µs). The WH sweep ([`report_wh_n150.md`](report_wh_n150.md)): `R_t ≤ 4` pays from 1 KB sticks
(1.27× at 1 KB, 2.39× at 4 KB, k = 4); `R_t = 16` 1.38–1.56× with 2–4 KB sticks; `R_t = 47` loses with 128–512 B
sticks (0.65–0.88×). At `R_t ≥ 64` a k = 2 split cannot add Tensix cores on this grid, so the `R_t = 64` regimes skip.

- **Why it loses where the TILE path is flat:** with the tile-rows on over half the grid the TILE split already
  buys little or nothing (0.77–1.08×); on sticks it also doubles the transfers at ~1 ns each, so
  `R_t = 64, W = 256` goes from 4 096 transfers in 8.1 µs to 8 192 in 13.2 µs.
- **Why it needs longer sticks at small `R_t` than the TILE path needs tiles:** each Tensix core keeps its
  64 transfers per tile-row whatever `k`, so only the tilize / reduce / untilize work (~150 ns per tile) and the
  bytes split; with 512 B sticks there is too little of either to pay for the combine.
- **Check in your own kernel:** count DRAM transfers per launch (sticks × pieces per stick, read + write) and
  multiply by ~1.1 ns (BH p150b); if that exceeds bytes ÷ ~420–435 GB/s, the transfers are count-bound and a split
  that adds pieces costs time, not saves it.

*How measured:* `DEVICE KERNEL DURATION [ns]`. Sweep: `test_width_split_reduce_rm_device_perf` (`EXAMPLES_SWEEPS=1`),
mean of 20 launches per cell after 5 warmup launches. Regimes: `test_width_split_regimes` (12 trials per variant
interleaved, a trial = mean of 5 launches, medians of the middle run; speedups min–max over 3 runs).
`bh-50-special-adamjanovic-for-reservation-188663`, BH p150b 11x10 = 110 Tensix cores. Full
table in [`report.md`](report.md). WH B0 n150 row: 20 passes of `test_width_split_regimes`, `bgd-lab-22-special-adamjanovic-for-reservation-169096`.

Reproduce:
`scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_width_split.py::test_width_split_regimes`

## ROW_MAJOR without a combine — `ROW_MAJOR` → `TILE`: small pieces pay when tile-rows are few

`rm_split.py` (`width_split_rm`): the op has nothing to combine across tile-columns — a layout conversion, interleaved DRAM
`Layout::ROW_MAJOR` bf16 in, interleaved DRAM `Layout::TILE` out — so a width split costs only more, smaller stick
transfers. k = 1 is the row split (whole tile-rows per Tensix core); k > 1 cuts every tile-row into k column groups
of Wt / k tiles on their own Tensix cores (32 reads of 2W / k bytes per tile-row each). Same three kernels for every
k. A second knob, `trim`, runs the tilize helper with `NoReconfigure` + `InitOnly` (no data-format reconfig after
`compute_kernel_hw_startup`, no trailing uninit) to measure the helper's per-launch fixed cost.

### Measured (bf16, median of 3, per-launch latency)
BH p150b, 11×10 = 110 Tensix cores: [`report_rm_no_combine_bh_p150b.md`](report_rm_no_combine_bh_p150b.md)
(`bh-50-special-adamjanovic-for-reservation-188663`, 1350 MHz).
WH B0 n150, 8×8 = 64 Tensix cores: [`report_rm_no_combine_wh_n150.md`](report_rm_no_combine_wh_n150.md)
(`bgd-lab-22-special-adamjanovic-for-reservation-180289`).

| R_t (tile-rows) | W (stick bytes) | BH p150b: k = 1 ns | best k | best ns | speedup | piece | WH B0 n150: k = 1 ns | best k | best ns | speedup | piece |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 (128 B) | 1 816 | 2 | 1 740 | 1.04× | 64 B | 2 858 | 1 | — | k = 2 0.99× | — |
| 1 | 256 (512 B) | 2 176 | 8 | 1 811 | **1.20×** | 64 B | 3 884 | 8 | 2 920 | **1.33×** | 64 B |
| 1 | 512 (1 KB) | 2 550 | 8 | 1 902 | 1.34× | 128 B | 4 938 | 16 | 3 013 | 1.64× | 64 B |
| 1 | 2 048 (4 KB) | 4 727 | 16 | 2 224 | **2.13×** | 256 B | 10 818 | 64 | 3 756 | **2.88×** | 64 B |
| 1 | 8 192 (16 KB) | 12 209 | 16 | 4 165 | **2.93×** | 1 KB | 29 847 | 64 | 8 134 | **3.67×** | 256 B |
| 2 | 1 024 (2 KB) | 3 447 | 8 | 2 296 | 1.50× | 256 B | 8 135 | 32 | 3 529 | 2.31× | 64 B |
| 4 | 256 (512 B) | 2 248 | 4 | 2 039 | 1.10× | 128 B | 4 110 | 8 | 3 205 | 1.28× | 64 B |
| 4 | 2 048 (4 KB) | 4 805 | 4 | 4 197 | 1.14× | 1 KB | 11 506 | 16 | 8 213 | 1.40× | 256 B |
| 16 | 128 (256 B) | 2 225 | 1 | — | k = 2 **0.81×** · k = 4 **0.50×** | — | 4 244 | 4 (64 Tensix cores) | 3 678 | **1.15×** | 64 B |
| 16 | 2 048 (4 KB) | 11 880 | 4 | 11 015 | 1.08× (k = 2 0.97×) | 1 KB | 24 217 | 1 | — | k = 2 0.95× | — |
| 64 | 256 (512 B) | 6 862 | — | — | k = 2 needs 128 Tensix cores | — | 13 534 | 4 | 12 858 | 1.05× (k = 2 0.97×) | 128 B |

`trim` (NoReconfigure + InitOnly) at k = 1 and at the best k: 0.97–1.04× on every cell on BH p150b, 0.94–1.04× on
WH B0 n150 — no measurable per-launch cost in the helper's reconfig / uninit here.

### When it helps / when it does not (ROW_MAJOR, no combine)
- **Helps:** few tile-rows (R_t ≤ 2–4 on 110 Tensix cores) — split down to **64 B–1 KB pieces**; the best k grows with
  the stick (k = 8 at 512 B–2 KB sticks, 16 at 4–16 KB). The reduce case's "keep pieces ≥ ~512 B" does **not**
  carry over: that floor came from its combine, which grows with k.
  **On WH B0 n150 (64 Tensix cores) the best k is larger and the gain bigger:** at R_t ≤ 2 tile-rows the best k cuts
  sticks down to **64 B pieces** (one tile-column of a bf16 stick: k = 64 at 4 KB sticks, 2.88× vs BH p150b's
  k = 16, 2.13×; k = 32 at R_t = 2, W = 1 024, 2.31× vs BH p150b's k = 8, 1.50×).
- **Does not help:** tile-rows already spread over a good part of the grid (R_t ≥ 16 here) with sticks ≤ 1 KB: the
  k-fold transfer count costs more than the idle Tensix cores it fills (R_t = 16, 1 KB sticks: k = 2 0.92×, k = 4
  0.81×; R_t = 47, 512 B sticks, k = 2: 0.74×). On WH B0 n150 the boundary sits later: **R_t = 16, W = 128, k = 4
  (16 → 64 Tensix cores, 64 B pieces) helps 1.13–1.15×** where BH p150b loses 0.52–0.53×. R_t = 16 with 4 KB sticks
  gains little on either board (k = 2: WH B0 n150 0.91–0.94×, BH p150b 0.95–0.96×; BH p150b k = 4, 1 KB pieces on
  64 Tensix cores: 1.08×, sweep). On WH B0 n150 R_t = 64, W = 2 048 peaks at k = 4, 1.06× (sweep); on BH p150b
  11x10 R_t = 64 has no k > 1 cell (it needs ≥ 128 Tensix cores).
- **Not a lever here:** the tilize helper's default reconfig / uninit (`trim`), at any k, on either board.

| Regime (same k on every board; k = 1 → k) | BH p150b · 11×10 = 110 Tensix cores | WH B0 n150 · 8×8 = 64 Tensix cores |
|---|--:|--:|
| **Helps:** `R_t = 1, W = 2 048, k = 16` (256 B pieces) | **2.07–2.11×** | **2.52–2.59×** |
| **Helps:** `R_t = 1, W = 8 192, k = 32` (512 B pieces) | **2.69–2.73×** | **3.43–3.49×** |
| **Helps:** `R_t = 2, W = 1 024, k = 8` (256 B pieces) | **1.53–1.56×** | **1.94–1.97×** |
| **Verdict flips:** `R_t = 16, W = 128, k = 4` (64 B pieces, 64 Tensix cores) | does not help, **0.52–0.53×** | **helps, 1.13–1.15×** |
| **Does not help:** `R_t = 16, W = 2 048, k = 2` (2 KB pieces) | 0.95–0.96× | 0.91–0.94× |

*How measured:* `DEVICE KERNEL DURATION [ns]`. Sweep: `test_width_split_rm_device_perf`, median of 3 per cell (the
reports above). Regimes: `test_width_split_rm_regimes` (both k checked bit-exact first, then 7 interleaved trials per
k, medians); BH p150b and WH B0 n150 ranges are min–max of 3 runs of the regimes test.
Each regime asserts against the number measured on that architecture; one
that needs more Tensix cores than the grid has skips.

Reproduce:
`scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_width_split_rm.py::test_width_split_rm_regimes`
