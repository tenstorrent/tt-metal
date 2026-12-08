# width_split — measured report

| stamp | value |
|---|---|
| box | `bgd-lab-16-special-dstoiljkovic-for-reservation-44175` |
| arch | Wormhole B0 (8×8 = 64 compute grid) |
| commit | `6f13238bd69` |
| date | 2026-07-24 |
| metric | `DEVICE KERNEL DURATION [ns]`, read **in-process** (`ttnn.ReadDeviceProfiler` + `ttnn.get_latest_programs_perf_data`) |
| method | 5 warmup + 20 timed launches per case, flush-bracketed, on-device duration averaged; whole `width × variant` matrix in one device session |

> Numbers are illustrative of the *effect*, not a CI bound — single-box, single-arch.
> Re-run `python -m ttnn.operations.examples.width_split` to measure your own widths.
> A different arch (e.g. Blackhole) should be **appended** as a new block, not overwritten.

The concept is one thing: a **wide, short tensor has no parallelism along its height**, so a
"split by tile-rows" strategy strands all the work on one core. **Width-splitting** — handing each
core a contiguous range of tile-columns — fills the grid. Compute is held trivial (one relu per
tile), inputs are interleaved DRAM, so the measured delta is purely **work distribution**: how many
cores the `Wt` tiles are spread over. `single_core` is what a tile-row split degenerates to for a
one-tile-row-tall tensor; `width_split` spreads the tiles over `min(Wt, grid)` cores.

## bfloat16, H=32 (one tile-row), interleaved DRAM, iters=1, trials=20

|   W  | Wt | variant | cores | ns/op | speedup vs single_core |
|-----:|---:|---|---:|---:|---:|
|   32 |  1 | single_core | 1 | 1817.0 | (base) |
|   32 |  1 | width_split | 1 | 1822.0 | 1.00× |
|  256 |  8 | single_core | 1 | 4292.4 | (base) |
|  256 |  8 | width_split | 8 | 1919.0 | **2.24×** |
| 1024 | 32 | single_core | 1 | 9613.2 | (base) |
| 1024 | 32 | width_split | 32 | 2262.8 | **4.25×** |
| 2048 | 64 | single_core | 1 | 16655.2 | (base) |
| 2048 | 64 | width_split | 64 | 2665.9 | **6.25×** |
| 4096 | 128 | single_core | 1 | 30885.2 | (base) |
| 4096 | 128 | width_split | 64 | 4202.7 | **7.35×** |
| 8192 | 256 | single_core | 1 | 59260.8 | (base) |
| 8192 | 256 | width_split | 64 | 7636.6 | **7.76×** |

### Reading it
- **Wt=1 → no benefit (1.00×).** A single tile-column can't be split — width_split also lands on 1
  core, so it correctly matches the baseline. This is the crossover: below the point where there's
  more than one chunk to spread, width-splitting has nothing to do.
- **Speedup scales with the grid as Wt grows.** Wt=8 → 8 cores → 2.24×; Wt=32 → 32 cores → 4.25×;
  Wt=64 → the full 64-core grid → 6.25×. `single_core` time grows ~linearly with Wt (one core does
  every tile serially); `width_split` stays nearly flat while it still has spare cores.
- **Saturation at the grid (64 cores).** Beyond Wt=64 every core is busy, so `width_split` time
  starts rising too (each core now owns >1 tile), but the gap keeps widening (7.35× → 7.76×) because
  `single_core` keeps growing linearly while `width_split` grows at 1/64 the rate.

**Takeaway:** for a wide-short tensor, splitting along the width to fill the grid is up to **~7.8×**
faster than the single-core (tile-row-split) baseline on this 64-core WH B0, and the benefit grows
with width. The only regime where it doesn't help is `Wt ≤ 1` (nothing to split).

## Helps / does-not-help calibration (Wormhole B0 n150)

| stamp | value |
|---|---|
| board | Wormhole B0 n150 (8×8 = 64 Tensix cores) |
| base commit | `adce58258c3` |
| test | `test_width_split_regimes` (bf16, H=32, interleaved DRAM) |
| method | 5 warmup launches per variant; then 12 trials per variant, interleaved single_core/width_split; a trial = mean `DEVICE KERNEL DURATION [ns]` over 5 launches (one profiler window); median compared |

Run 1 (min–max over the 12 trials):

| regime | W | Wt (tiles) | width_split Tensix cores | single_core median ns | width_split median ns | speedup |
|---|--:|--:|--:|---|---|--:|
| helps_wt64 | 2048 | 64 | 64 | 16831.8 (16766.0–16880.6) | 2719.9 (2635.2–2796.2) | 6.19× |
| does_not_help_wt2 | 64 | 2 | 2 | 2075.9 (2042.8–2113.2) | 2105.3 (1994.8–2513.6) | 0.99× |

Speedups over four runs: helps_wt64 6.19 / 6.10 / 6.07 / 6.06×; does_not_help_wt2 0.99 / 0.91 / 0.98 / 0.89×.
The Wt=2 width_split trials are bimodal (≈2.0 µs or ≈2.4 µs), which is why its median moves between runs.

Crossover sweep (`test_width_split_device_perf`, `WS_WIDTHS=32,64,96,128,256,2048`, mean of 20 launches):

| W | Wt | single_core ns | width_split ns | speedup |
|--:|--:|--:|--:|--:|
| 32 | 1 | 1823.5 | 1828.2 | 1.00× |
| 64 | 2 | 2106.2 | 2159.1 | 0.98× |
| 96 | 3 | 2512.8 | 1933.6 | 1.30× |
| 128 | 4 | 2872.9 | 1966.0 | 1.46× |
| 256 | 8 | 4305.4 | 1932.2 | 2.23× |
| 2048 | 64 | 16800.8 | 2778.7 | 6.05× |

**Correction:** the earlier "only `Wt ≤ 1` does not benefit" is too optimistic — `Wt = 2` is also flat
or slower (one 8-tile read block on one Tensix core is already at the ~1.8 µs launch floor). The split
pays from `Wt = 3`.

## Blackhole p150b 11x10 — bh-50-special-adamjanovic-for-reservation-188663

| stamp | value |
|---|---|
| arch / board | Blackhole p150b, compute grid 11×10 = 110 Tensix cores, 8 DRAM banks, AICLK 1350 MHz, firmware 19.7.0 |
| build | Release |
| metric / method | `DEVICE KERNEL DURATION [ns]`: `test_width_split_device_perf` (mean of 20 launches per cell) and `test_width_split_regimes` (5 warmup launches; 12 trials per variant interleaved, a trial = mean of 5 launches; medians compared; 3 runs) |

### Sweep (`test_width_split_device_perf`) — bfloat16, H=32 (one tile-row), interleaved DRAM, iters=1, trials=20

|   W  | Wt (tiles) | variant | Tensix cores | ns/op | speedup vs single_core |
|-----:|---:|---|---:|---:|---:|
|   32 |   1 | single_core | 1 | 1037.0 | (base) |
|   32 |   1 | width_split | 1 | 1012.1 | 1.02× |
|  256 |   8 | single_core | 1 | 2493.5 | (base) |
|  256 |   8 | width_split | 8 | 1143.4 | **2.18×** |
| 1024 |  32 | single_core | 1 | 6169.2 | (base) |
| 1024 |  32 | width_split | 32 | 1238.3 | **4.98×** |
| 2048 |  64 | single_core | 1 | 11073.4 | (base) |
| 2048 |  64 | width_split | 64 | 1464.8 | **7.56×** |
| 4096 | 128 | single_core | 1 | 20893.2 | (base) |
| 4096 | 128 | width_split | 110 | 1881.8 | **11.10×** |
| 8192 | 256 | single_core | 1 | 40538.8 | (base) |
| 8192 | 256 | width_split | 110 | 2994.6 | **13.54×** |

Crossover sweep (`test_width_split_device_perf`, `WS_WIDTHS=32,64,96,128,256`, mean of 20 launches):

| W | Wt | single_core ns | width_split ns | speedup |
|--:|--:|--:|--:|--:|
| 32 | 1 | 1025.0 | 1019.9 | 1.01× |
| 64 | 2 | 1224.9 | 1024.8 | 1.20× |
| 96 | 3 | 1454.7 | 1053.2 | 1.38× |
| 128 | 4 | 1655.4 | 1073.3 | 1.54× |
| 256 | 8 | 2498.7 | 1137.1 | 2.20× |

### Regimes (`test_width_split_regimes` on BH p150b 11x10)

Medians of the middle run (min–max over its 12 trials); speedup min–max over 3 runs.

| regime | W | Wt (tiles) | width_split Tensix cores | single_core median ns | width_split median ns | speedup | test asserts (bound from `regime_bound`) |
|---|--:|--:|--:|---|---|--:|---|
| helps_wt64 | 2048 | 64 | 64 | 11095.1 | 1465.0 | 7.47–7.60× | helps, `measured` WH 6.19× / BH 7.47–7.60× |
| measure_wt2 | 64 | 2 | 2 | 1237.3 | 1034.0 | 1.19–1.20× | measure (logged only — verdict differs by arch) — WH 0.89–0.99× |
| does_not_help_wt1 | 32 | 1 | 1 | 1031.8 | 1025.8 | 1.00–1.01× | does_not_help, `measured` WH 1.00× / BH 1.00–1.01× |

### Reading it
- **Wt = 2 tiles already pays on BH p150b (1.19–1.20×)**, where WH B0 n150 is flat (0.89–0.99×). The launch
  floor is ~1.0 µs (Wt = 1 tile: 1037 ns) versus ~1.8 µs on WH B0, and the second tile adds ~200 ns to
  `single_core`; that saving survives the second Tensix core's startup on BH p150b and does not on WH B0.
  Only Wt = 1 tile (nothing to split) is flat on BH p150b.
- **The grid keeps scaling past 64 Tensix cores.** WH B0 n150 saturates at 64 Tensix cores (7.35× at
  Wt = 128 tiles); BH p150b uses 110 Tensix cores and reaches 11.10× at Wt = 128 tiles and 13.54× at 256 tiles.
- **Per-tile cost** on `single_core` is ~160 ns on BH p150b vs ~235 ns on WH B0 n150, so the absolute times
  are ~1.5× lower on BH p150b at every width; at equal Tensix-core count (Wt = 8–64 tiles) the speedups are
  similar (BH p150b 2.18–7.56× vs WH B0 n150 2.24–6.25×).


## Reduce case (per-row combine) — Blackhole p150b 11x10, bh-50-special-adamjanovic-for-reservation-188663

| stamp | value |
|---|---|
| arch / board | Blackhole p150b, compute grid **11×10 = 110 Tensix cores**, AICLK 1350 MHz |
| op | `y = x − mean_W(x)` per row; bf16 `Layout::TILE`, `TensorMemoryLayout::INTERLEAVED` DRAM in and out, shape `[32·R_t, 32·Wt]` |
| compute | HiFi4 `REDUCE_ROW` (scaler 1/W, fp32 DST) + `sub_tiles_bcast_cols`, 4 tiles per DST block; slice resident in L1 between the two |
| combine | `k > 1`: symmetric all-gather of the 1-tile partials in one round (faces 0 and 2 only: 2 × 512 B writes per member per destination, write barrier then semaphore increment), sum in member order with FPU accumulate-to-DST |
| metric / method | `DEVICE KERNEL DURATION [ns]`; sweep `test_width_split_reduce_device_perf` (`EXAMPLES_SWEEPS=1`) = 5 warmup + mean of 20 launches per cell, correctness asserted per cell; regimes `test_width_split_regimes` = 12 trials per variant interleaved, a trial = mean of 5 launches, medians, 3 runs |
| variants | `row_split_reduce` (baseline): whole tile-rows per Tensix core over min(R_t, 110) Tensix cores. `width_split_reduce`: groups of k consecutive Tensix cores (row-major), min(R_t, 110 // k) groups, slice = Wt / k tiles |

### Sweep — R_t × Wt × k (kept: k divides Wt, R_t · k ≤ 2 × 110)

DRAM GB/s = (input + output bytes) / time = 2 · R_t · Wt · 2048 B / ns. Bold: ≥ 1.10×. When R_t · k > 110 there are
fewer groups than tile-rows and some groups process 2 tile-rows in turn (R_t = 16, k = 8: 13 groups on 104 Tensix
cores; R_t = 64, k = 2: 55 groups on 110; R_t = 128, k = 1: 18 Tensix cores take 2 tile-rows).

| R_t (tile-rows) | Wt (tiles) | variant | k | Tensix cores | tiles per slice | ns/op | DRAM GB/s | vs k = 1 |
|--:|--:|---|--:|--:|--:|--:|--:|--:|
| 1 | 4 | row_split_reduce | 1 | 1 | 4 | 2 022.4 | 8.1 | (base) |
| 1 | 4 | width_split_reduce | 2 | 2 | 2 | 2 342.8 | 7.0 | 0.86× |
| 1 | 4 | width_split_reduce | 4 | 4 | 1 | 2 476.8 | 6.6 | 0.82× |
| 1 | 8 | row_split_reduce | 1 | 1 | 8 | 2 923.8 | 11.2 | (base) |
| 1 | 8 | width_split_reduce | 2 | 2 | 4 | 2 636.4 | 12.4 | **1.11×** |
| 1 | 8 | width_split_reduce | 4 | 4 | 2 | 2 614.9 | 12.5 | **1.12×** |
| 1 | 8 | width_split_reduce | 8 | 8 | 1 | 3 124.7 | 10.5 | 0.94× |
| 1 | 16 | row_split_reduce | 1 | 1 | 16 | 4 733.2 | 13.8 | (base) |
| 1 | 16 | width_split_reduce | 2 | 2 | 8 | 3 568.9 | 18.4 | **1.33×** |
| 1 | 16 | width_split_reduce | 4 | 4 | 4 | 2 881.6 | 22.7 | **1.64×** |
| 1 | 16 | width_split_reduce | 8 | 8 | 2 | 3 325.7 | 19.7 | **1.42×** |
| 1 | 16 | width_split_reduce | 16 | 16 | 1 | 5 221.2 | 12.6 | 0.91× |
| 1 | 32 | row_split_reduce | 1 | 1 | 32 | 8 315.5 | 15.8 | (base) |
| 1 | 32 | width_split_reduce | 2 | 2 | 16 | 5 347.4 | 24.5 | **1.56×** |
| 1 | 32 | width_split_reduce | 4 | 4 | 8 | 3 841.7 | 34.1 | **2.16×** |
| 1 | 32 | width_split_reduce | 8 | 8 | 4 | 3 599.1 | 36.4 | **2.31×** |
| 1 | 32 | width_split_reduce | 16 | 16 | 2 | 5 374.2 | 24.4 | **1.55×** |
| 1 | 32 | width_split_reduce | 32 | 32 | 1 | 9 246.3 | 14.2 | 0.90× |
| 1 | 64 | row_split_reduce | 1 | 1 | 64 | 15 478.0 | 16.9 | (base) |
| 1 | 64 | width_split_reduce | 2 | 2 | 32 | 8 974.6 | 29.2 | **1.72×** |
| 1 | 64 | width_split_reduce | 4 | 4 | 16 | 5 655.8 | 46.3 | **2.74×** |
| 1 | 64 | width_split_reduce | 8 | 8 | 8 | 4 602.4 | 57.0 | **3.36×** |
| 1 | 64 | width_split_reduce | 16 | 16 | 4 | 5 683.1 | 46.1 | **2.72×** |
| 1 | 64 | width_split_reduce | 32 | 32 | 2 | 9 501.5 | 27.6 | **1.63×** |
| 1 | 64 | width_split_reduce | 64 | 64 | 1 | 17 951.4 | 14.6 | 0.86× |
| 16 | 4 | row_split_reduce | 1 | 16 | 4 | 2 392.3 | 109.6 | (base) |
| 16 | 4 | width_split_reduce | 2 | 32 | 2 | 2 723.4 | 96.3 | 0.88× |
| 16 | 4 | width_split_reduce | 4 | 64 | 1 | 2 838.8 | 92.3 | 0.84× |
| 16 | 8 | row_split_reduce | 1 | 16 | 8 | 3 454.2 | 151.8 | (base) |
| 16 | 8 | width_split_reduce | 2 | 32 | 4 | 3 331.4 | 157.4 | 1.04× |
| 16 | 8 | width_split_reduce | 4 | 64 | 2 | 3 501.9 | 149.7 | 0.99× |
| 16 | 8 | width_split_reduce | 8 | 104 | 1 | 6 028.7 | 87.0 | 0.57× |
| 16 | 16 | row_split_reduce | 1 | 16 | 16 | 5 514.9 | 190.1 | (base) |
| 16 | 16 | width_split_reduce | 2 | 32 | 8 | 4 885.9 | 214.6 | **1.13×** |
| 16 | 16 | width_split_reduce | 4 | 64 | 4 | 4 853.5 | 216.0 | **1.14×** |
| 16 | 16 | width_split_reduce | 8 | 104 | 2 | 6 491.1 | 161.5 | 0.85× |
| 16 | 32 | row_split_reduce | 1 | 16 | 32 | 9 359.3 | 224.1 | (base) |
| 16 | 32 | width_split_reduce | 2 | 32 | 16 | 8 025.5 | 261.3 | **1.17×** |
| 16 | 32 | width_split_reduce | 4 | 64 | 8 | 8 010.7 | 261.8 | **1.17×** |
| 16 | 32 | width_split_reduce | 8 | 104 | 4 | 8 704.3 | 240.9 | 1.08× |
| 16 | 64 | row_split_reduce | 1 | 16 | 64 | 17 400.7 | 241.0 | (base) |
| 16 | 64 | width_split_reduce | 2 | 32 | 32 | 13 900.9 | 301.7 | **1.25×** |
| 16 | 64 | width_split_reduce | 4 | 64 | 16 | 14 168.2 | 296.0 | **1.23×** |
| 16 | 64 | width_split_reduce | 8 | 104 | 8 | 13 839.5 | 303.1 | **1.26×** |
| 64 | 4 | row_split_reduce | 1 | 64 | 4 | 3 826.0 | 274.1 | (base) |
| 64 | 4 | width_split_reduce | 2 | 110 | 2 | 4 992.4 | 210.0 | 0.77× |
| 64 | 8 | row_split_reduce | 1 | 64 | 8 | 6 463.7 | 324.5 | (base) |
| 64 | 8 | width_split_reduce | 2 | 110 | 4 | 8 029.2 | 261.2 | 0.81× |
| 64 | 16 | row_split_reduce | 1 | 64 | 16 | 12 799.9 | 327.7 | (base) |
| 64 | 16 | width_split_reduce | 2 | 110 | 8 | 13 503.0 | 310.6 | 0.95× |
| 64 | 32 | row_split_reduce | 1 | 64 | 32 | 25 114.5 | 334.0 | (base) |
| 64 | 32 | width_split_reduce | 2 | 110 | 16 | 24 200.8 | 346.6 | 1.04× |
| 64 | 64 | row_split_reduce | 1 | 64 | 64 | 49 452.4 | 339.3 | (base) |
| 64 | 64 | width_split_reduce | 2 | 110 | 32 | 45 824.2 | 366.1 | 1.08× |
| 128 | 4 | row_split_reduce | 1 | 110 | 4 | 6 560.9 | 319.6 | (base) |
| 128 | 8 | row_split_reduce | 1 | 110 | 8 | 12 961.5 | 323.6 | (base) |
| 128 | 16 | row_split_reduce | 1 | 110 | 16 | 23 422.0 | 358.2 | (base) |
| 128 | 32 | row_split_reduce | 1 | 110 | 32 | 45 336.7 | 370.1 | (base) |
| 128 | 64 | row_split_reduce | 1 | 110 | 64 | 86 371.6 | 388.5 | (base) |

### Regimes (`test_width_split_regimes`, this board)

| regime | R_t | Wt | k | Tensix cores | tiles per slice | row_split_reduce median ns | width_split_reduce median ns | speedup (3 runs) | test asserts |
|---|--:|--:|--:|---|--:|---|---|---|---|
| reduce_helps_rt1_wt32_k8 | 1 | 32 | 8 | 1 → 8 | 4 | 8 400.2 | 3 712.2 | 2.26× (2.26–2.26) | helps, `measured` BH 2.26× / WH 1.99–2.03× |
| reduce_does_not_help_rt64_wt16_k2 | 64 | 16 | 2 | 64 → 110 | 8 | 12 830.1 | 13 668.5 | 0.94× (0.93–0.94) | does_not_help, `measured` BH 0.93–0.94× (skips on ≤ 65 Tensix cores) |
| reduce_measure_rt64_wt8_k2 | 64 | 8 | 2 | 64 → 110 | 4 | 6 486.8 | 8 079.4 | 0.80× (0.80–0.80) | BH `does_not_help` (`measured` 0.80×); skips on ≤ 65 Tensix cores |

On this grid k = 2 at R_t = 64 cannot give every tile-row its own pair of Tensix cores (that needs 128): 55 groups
run, 9 of them take two tile-rows, so the busiest Tensix cores do the baseline's `Wt` tiles plus two combines. That
is why `reduce_measure_rt64_wt8_k2` (4-tile slices) is a clear 0.80× loss here and is asserted as `does_not_help`
on BH.

### Combine cost, isolated

Same 4 tiles per Tensix core, so the extra time over `k = 1, Wt = 4` is the combine:

| k | Wt | ns | combine ≈ |
|--:|--:|--:|--:|
| 1 | 4 | 2 022.4 | — |
| 2 | 8 | 2 636.4 | 0.61 µs |
| 4 | 16 | 2 881.6 | 0.86 µs |
| 8 | 32 | 3 599.1 | 1.58 µs |
| 16 | 64 | 5 683.1 | 3.66 µs |

Partial size: the two 512 B face writes were chosen over one 1536 B write of faces 0–2 because each member
ingests k partials.

Precision note: the first combine summed with a dest-reuse add (DST → SrcA each step); SrcA's 19-bit format
truncated the running sum by ~1 ulp per add, max abs error 0.019 / 0.042 / 0.067 / 0.17 at k = 8 / 16 / 32 /
64. Summing pairs straight from the CB with FPU accumulate-to-DST: ≤ 0.010 at every k (the test asserts < 0.03).
A bf16 DST (no fp32 accumulation) failed `R_t = 1, Wt = 64, k = 1` at PCC 0.9966: the row-sum across 64 tiles
loses the small per-tile increments.

### Few wide rows (`R_t = 4`) — this board

Same method (mean of 20 launches, correctness asserted):
`EXAMPLES_SWEEPS=1 WSR_ROWS=4 WSR_WTS=128,256 WSR_KS=1,8,16,32` on `test_width_split_reduce_device_perf`
(`python -m ttnn.operations.examples.width_split --reduce --rows 4 --wts 128,256 --ks 8,16,32` runs the same cells).

| R_t | Wt | variant | k | Tensix cores | tiles per slice | ns/op | DRAM GB/s | vs k = 1 |
|--:|--:|---|--:|--:|--:|--:|--:|--:|
| 4 | 128 | row_split_reduce | 1 | 4 | 128 | 29 925.1 | 70.1 | (base) |
| 4 | 128 | width_split_reduce | 8 | 32 | 16 | 9 018.7 | 232.5 | **3.32×** |
| 4 | 128 | width_split_reduce | 16 | 64 | 8 | 10 305.8 | 203.5 | **2.90×** |
| 4 | 128 | width_split_reduce | 32 | 96 | 4 | 19 418.2 | 108.0 | **1.54×** |

k = 32 needs 128 Tensix cores for 4 tile-rows: 3 groups run on 96 and one of them takes 2 tile-rows. Wt = 256 is
skipped: its k = 1 baseline needs 2 · 256 + 13 = 525 tiles of circular buffers (1 075 200 B), over the 921 600 B
per-Tensix-core budget `validate_reduce` enforces, so it has no BH 11x10 number.

With this example's all-gather combine, k = 8 stays best even when a row is 128 tiles wide and k = 16 would still
leave 8 tiles per slice: the all-gather's k-fold ingest outgrows the per-core work saved. The `k ≤ 8` bound is a
property of the all-gather, not of the split: `tensix_all_reduce` (its README) measures a root reduce + one
multicast return and reduce-scatter + multicast well below an all-gather of the same group, so with those
combines the best k is larger. Not measured here: the `R_t = 4` sweep with a root + multicast combine.

### Reading it
- **Grid nearly empty (`R_t = 1`): the split pays from Wt = 8** (k = 2–4, 2–4 tiles per slice, 1.11–1.12×) and grows
  with Wt: 1.64× at Wt = 16 (k = 4), 2.31× at Wt = 32 (k = 8), 3.36× at Wt = 64 (k = 8). Best slice is 4–8 tiles.
  Wt = 4 loses at every k (0.82–0.86×): the ~0.6 µs combine is more than the 2 tiles × ~225 ns it saves.
- **1-tile slices always lose** (0.57–0.94×), and **k ≥ 16** loses its gain: the all-gather's cost grows with k
  (each member sends and receives k partials), ~3.7 µs at k = 16; a 1-tile-slice launch takes ~9.2 µs at k = 32
  and ~18 µs at k = 64.
- **Tile-rows already on over half the grid (`R_t = 64`): 0.77–1.08×.** The 64-Tensix-core baseline already
  moves 274–339 GB/s (~420–435 GB/s is the read + write ceiling `double_buffer` reaches on this board), and k = 2
  oversubscribes the 110 Tensix cores (above): 4–8 tiles per slice lose (0.77–0.81×), 16 tiles flat (0.95×),
  32–64 tiles a small gain (1.04–1.08×). `R_t = 128` runs only the baseline (k = 2 exceeds 2 × 110).
- **`R_t = 16` (16 of 110 Tensix cores): small gains, 1.04–1.26× at k = 2–8** with ≥ 4 tiles per slice; the baseline
  already reaches 152–241 GB/s at Wt ≥ 8, so the DRAM ceiling caps the gain long before the grid runs out.

## Reduce case on ROW_MAJOR sticks — Blackhole p150b 11x10, bh-50-special-adamjanovic-for-reservation-188663

| stamp | value |
|---|---|
| arch / board | Blackhole p150b, compute grid **11×10 = 110 Tensix cores**, AICLK 1350 MHz |
| op | the same `y = x − mean_W(x)`; bf16 `Layout::ROW_MAJOR`, `TensorMemoryLayout::INTERLEAVED` DRAM in and out, shape `[32·R_t, W]`; one DRAM page = one stick of W datums = 2·W bytes |
| kernels | `ws_reduce_*.cpp` built with `WS_ROW_MAJOR`: per tile-row, the reader issues **32 reads of 2·W / k bytes** (its piece of each stick) and one barrier; compute tilizes the slice (S = Wt / k tiles), reduces / combines / applies exactly as the TILE path, untilizes; the writer issues 32 writes of 2·W / k bytes and one barrier. Combine unchanged (1 KB partials, one symmetric round) |
| metric / method | `DEVICE KERNEL DURATION [ns]`; sweep `test_width_split_reduce_rm_device_perf` (`EXAMPLES_SWEEPS=1`) = 5 warmup + mean of 20 launches per cell, correctness asserted per cell; regimes `test_width_split_regimes` = 12 trials per variant interleaved, a trial = mean of 5 launches, medians, 3 runs |
| variants | `row_split_reduce` (baseline, k = 1): whole sticks, whole tile-rows per Tensix core. `width_split_reduce`: groups of k Tensix cores, each owning a 2·W / k byte piece of every stick of its tile-rows |

### Sweep — R_t × W × k (k ∈ {1, 2, 4}, kept: k divides Wt, R_t · k ≤ 2 × 110)

piece B = bytes per DRAM transfer (stick piece); transfers per launch = 2 · 32 · R_t · k (read + write), whatever
the stick width; DRAM GB/s = 2 · R_t · 32 · stick B / ns; Mxfer/s = transfers / ns × 1000. R_t · k > 110 puts 2
tile-rows on some groups (R_t = 47, k = 4: 108 Tensix cores; R_t = 64, k = 2: 110; R_t = 128, k = 1: 110).

| R_t | W | stick B | variant | k | Tensix cores | piece B | transfers | ns/op | DRAM GB/s | Mxfer/s | vs k = 1 |
|--:|--:|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 64 | 128 | row_split_reduce | 1 | 1 | 128 | 64 | 3 997.7 | 2.0 | 16 | (base) |
| 1 | 64 | 128 | width_split_reduce | 2 | 2 | 64 | 128 | 4 603.4 | 1.8 | 28 | 0.87× |
| 1 | 128 | 256 | row_split_reduce | 1 | 1 | 256 | 64 | 4 282.8 | 3.8 | 15 | (base) |
| 1 | 128 | 256 | width_split_reduce | 2 | 2 | 128 | 128 | 4 630.1 | 3.5 | 28 | 0.92× |
| 1 | 128 | 256 | width_split_reduce | 4 | 4 | 64 | 256 | 4 821.6 | 3.4 | 53 | 0.89× |
| 1 | 256 | 512 | row_split_reduce | 1 | 1 | 512 | 64 | 4 822.8 | 6.8 | 13 | (base) |
| 1 | 256 | 512 | width_split_reduce | 2 | 2 | 256 | 128 | 4 896.1 | 6.7 | 26 | 0.99× |
| 1 | 256 | 512 | width_split_reduce | 4 | 4 | 128 | 256 | 4 869.6 | 6.7 | 53 | 0.99× |
| 1 | 512 | 1024 | row_split_reduce | 1 | 1 | 1024 | 64 | 5 754.8 | 11.4 | 11 | (base) |
| 1 | 512 | 1024 | width_split_reduce | 2 | 2 | 512 | 128 | 5 454.7 | 12.0 | 23 | 1.06× |
| 1 | 512 | 1024 | width_split_reduce | 4 | 4 | 256 | 256 | 5 131.4 | 12.8 | 50 | 1.12× |
| 1 | 1024 | 2048 | row_split_reduce | 1 | 1 | 2048 | 64 | 7 693.2 | 17.0 | 8 | (base) |
| 1 | 1024 | 2048 | width_split_reduce | 2 | 2 | 1024 | 128 | 6 399.4 | 20.5 | 20 | 1.20× |
| 1 | 1024 | 2048 | width_split_reduce | 4 | 4 | 512 | 256 | 5 690.0 | 23.0 | 45 | 1.35× |
| 1 | 2048 | 4096 | row_split_reduce | 1 | 1 | 4096 | 64 | 12 530.4 | 20.9 | 5 | (base) |
| 1 | 2048 | 4096 | width_split_reduce | 2 | 2 | 2048 | 128 | 8 279.2 | 31.7 | 15 | 1.51× |
| 1 | 2048 | 4096 | width_split_reduce | 4 | 4 | 1024 | 256 | 6 625.1 | 39.6 | 39 | 1.89× |
| 4 | 64 | 128 | row_split_reduce | 1 | 4 | 128 | 256 | 4 056.2 | 8.1 | 63 | (base) |
| 4 | 64 | 128 | width_split_reduce | 2 | 8 | 64 | 512 | 4 680.6 | 7.0 | 109 | 0.87× |
| 4 | 128 | 256 | row_split_reduce | 1 | 4 | 256 | 256 | 4 350.7 | 15.1 | 59 | (base) |
| 4 | 128 | 256 | width_split_reduce | 2 | 8 | 128 | 512 | 4 719.9 | 13.9 | 108 | 0.92× |
| 4 | 128 | 256 | width_split_reduce | 4 | 16 | 64 | 1024 | 4 946.1 | 13.3 | 207 | 0.88× |
| 4 | 256 | 512 | row_split_reduce | 1 | 4 | 512 | 256 | 4 876.6 | 26.9 | 52 | (base) |
| 4 | 256 | 512 | width_split_reduce | 2 | 8 | 256 | 512 | 4 989.8 | 26.3 | 103 | 0.98× |
| 4 | 256 | 512 | width_split_reduce | 4 | 16 | 128 | 1024 | 4 997.3 | 26.2 | 205 | 0.98× |
| 4 | 512 | 1024 | row_split_reduce | 1 | 4 | 1024 | 256 | 5 829.2 | 45.0 | 44 | (base) |
| 4 | 512 | 1024 | width_split_reduce | 2 | 8 | 512 | 512 | 5 545.6 | 47.3 | 92 | 1.05× |
| 4 | 512 | 1024 | width_split_reduce | 4 | 16 | 256 | 1024 | 5 262.1 | 49.8 | 195 | 1.11× |
| 4 | 1024 | 2048 | row_split_reduce | 1 | 4 | 2048 | 256 | 7 783.9 | 67.4 | 33 | (base) |
| 4 | 1024 | 2048 | width_split_reduce | 2 | 8 | 1024 | 512 | 6 493.9 | 80.7 | 79 | 1.20× |
| 4 | 1024 | 2048 | width_split_reduce | 4 | 16 | 512 | 1024 | 5 813.1 | 90.2 | 176 | 1.34× |
| 4 | 2048 | 4096 | row_split_reduce | 1 | 4 | 4096 | 256 | 13 055.9 | 80.3 | 20 | (base) |
| 4 | 2048 | 4096 | width_split_reduce | 2 | 8 | 2048 | 512 | 9 335.5 | 112.3 | 55 | 1.40× |
| 4 | 2048 | 4096 | width_split_reduce | 4 | 16 | 1024 | 1024 | 7 507.1 | 139.7 | 136 | 1.74× |
| 16 | 64 | 128 | row_split_reduce | 1 | 16 | 128 | 1024 | 4 153.9 | 31.6 | 247 | (base) |
| 16 | 64 | 128 | width_split_reduce | 2 | 32 | 64 | 2048 | 5 285.4 | 24.8 | 387 | 0.79× |
| 16 | 128 | 256 | row_split_reduce | 1 | 16 | 256 | 1024 | 4 400.1 | 59.6 | 233 | (base) |
| 16 | 128 | 256 | width_split_reduce | 2 | 32 | 128 | 2048 | 5 317.1 | 49.3 | 385 | 0.83× |
| 16 | 128 | 256 | width_split_reduce | 4 | 64 | 64 | 4096 | 7 341.8 | 35.7 | 558 | 0.60× |
| 16 | 256 | 512 | row_split_reduce | 1 | 16 | 512 | 1024 | 4 995.9 | 104.9 | 205 | (base) |
| 16 | 256 | 512 | width_split_reduce | 2 | 32 | 256 | 2048 | 5 616.4 | 93.3 | 365 | 0.89× |
| 16 | 256 | 512 | width_split_reduce | 4 | 64 | 128 | 4096 | 7 454.5 | 70.3 | 549 | 0.67× |
| 16 | 512 | 1024 | row_split_reduce | 1 | 16 | 1024 | 1024 | 6 738.1 | 155.6 | 152 | (base) |
| 16 | 512 | 1024 | width_split_reduce | 2 | 32 | 512 | 2048 | 6 713.1 | 156.2 | 305 | 1.00× |
| 16 | 512 | 1024 | width_split_reduce | 4 | 64 | 256 | 4096 | 7 866.9 | 133.3 | 521 | 0.86× |
| 16 | 1024 | 2048 | row_split_reduce | 1 | 16 | 2048 | 1024 | 11 337.6 | 185.0 | 90 | (base) |
| 16 | 1024 | 2048 | width_split_reduce | 2 | 32 | 1024 | 2048 | 9 951.6 | 210.7 | 206 | 1.14× |
| 16 | 1024 | 2048 | width_split_reduce | 4 | 64 | 512 | 4096 | 8 954.0 | 234.2 | 457 | 1.27× |
| 16 | 2048 | 4096 | row_split_reduce | 1 | 16 | 4096 | 1024 | 21 080.7 | 199.0 | 49 | (base) |
| 16 | 2048 | 4096 | width_split_reduce | 2 | 32 | 2048 | 2048 | 17 104.1 | 245.2 | 120 | 1.23× |
| 16 | 2048 | 4096 | width_split_reduce | 4 | 64 | 1024 | 4096 | 14 057.4 | 298.4 | 291 | 1.50× |
| 47 | 64 | 128 | row_split_reduce | 1 | 47 | 128 | 3008 | 5 456.4 | 70.6 | 551 | (base) |
| 47 | 64 | 128 | width_split_reduce | 2 | 94 | 64 | 6016 | 8 899.9 | 43.3 | 676 | 0.61× |
| 47 | 128 | 256 | row_split_reduce | 1 | 47 | 256 | 3008 | 5 776.4 | 133.3 | 521 | (base) |
| 47 | 128 | 256 | width_split_reduce | 2 | 94 | 128 | 6016 | 8 961.4 | 85.9 | 671 | 0.64× |
| 47 | 128 | 256 | width_split_reduce | 4 | 108 | 64 | 12032 | 14 943.6 | 51.5 | 805 | 0.39× |
| 47 | 256 | 512 | row_split_reduce | 1 | 47 | 512 | 3008 | 7 177.3 | 214.6 | 419 | (base) |
| 47 | 256 | 512 | width_split_reduce | 2 | 94 | 256 | 6016 | 9 675.2 | 159.2 | 622 | 0.74× |
| 47 | 256 | 512 | width_split_reduce | 4 | 108 | 128 | 12032 | 16 168.5 | 95.3 | 744 | 0.44× |
| 47 | 512 | 1024 | row_split_reduce | 1 | 47 | 1024 | 3008 | 10 941.6 | 281.5 | 275 | (base) |
| 47 | 512 | 1024 | width_split_reduce | 2 | 94 | 512 | 6016 | 11 651.1 | 264.4 | 516 | 0.94× |
| 47 | 512 | 1024 | width_split_reduce | 4 | 108 | 256 | 12032 | 17 244.2 | 178.6 | 698 | 0.63× |
| 47 | 1024 | 2048 | row_split_reduce | 1 | 47 | 2048 | 3008 | 19 440.1 | 316.9 | 155 | (base) |
| 47 | 1024 | 2048 | width_split_reduce | 2 | 94 | 1024 | 6016 | 16 945.4 | 363.5 | 355 | 1.15× |
| 47 | 1024 | 2048 | width_split_reduce | 4 | 108 | 512 | 12032 | 20 767.2 | 296.6 | 579 | 0.94× |
| 47 | 2048 | 4096 | row_split_reduce | 1 | 47 | 4096 | 3008 | 38 351.3 | 321.3 | 78 | (base) |
| 47 | 2048 | 4096 | width_split_reduce | 2 | 94 | 2048 | 6016 | 33 952.6 | 362.9 | 177 | 1.13× |
| 47 | 2048 | 4096 | width_split_reduce | 4 | 108 | 1024 | 12032 | 32 163.8 | 383.1 | 374 | 1.19× |
| 64 | 64 | 128 | row_split_reduce | 1 | 64 | 128 | 4096 | 6 534.9 | 80.2 | 627 | (base) |
| 64 | 64 | 128 | width_split_reduce | 2 | 110 | 64 | 8192 | 12 254.8 | 42.8 | 668 | 0.53× |
| 64 | 128 | 256 | row_split_reduce | 1 | 64 | 256 | 4096 | 7 028.9 | 149.2 | 583 | (base) |
| 64 | 128 | 256 | width_split_reduce | 2 | 110 | 128 | 8192 | 12 365.5 | 84.8 | 662 | 0.57× |
| 64 | 256 | 512 | row_split_reduce | 1 | 64 | 512 | 4096 | 8 093.1 | 259.1 | 506 | (base) |
| 64 | 256 | 512 | width_split_reduce | 2 | 110 | 256 | 8192 | 13 096.7 | 160.1 | 626 | 0.62× |
| 64 | 512 | 1024 | row_split_reduce | 1 | 64 | 1024 | 4096 | 13 068.8 | 320.9 | 313 | (base) |
| 64 | 512 | 1024 | width_split_reduce | 2 | 110 | 512 | 8192 | 16 277.2 | 257.7 | 503 | 0.80× |
| 64 | 1024 | 2048 | row_split_reduce | 1 | 64 | 2048 | 4096 | 24 396.3 | 343.8 | 168 | (base) |
| 64 | 1024 | 2048 | width_split_reduce | 2 | 110 | 1024 | 8192 | 24 519.2 | 342.1 | 334 | 0.99× |
| 64 | 2048 | 4096 | row_split_reduce | 1 | 64 | 4096 | 4096 | 48 964.1 | 342.6 | 84 | (base) |
| 64 | 2048 | 4096 | width_split_reduce | 2 | 110 | 2048 | 8192 | 44 530.1 | 376.8 | 184 | 1.10× |
| 128 | 64 | 128 | row_split_reduce | 1 | 110 | 128 | 8192 | 10 765.9 | 97.4 | 761 | (base) |
| 128 | 128 | 256 | row_split_reduce | 1 | 110 | 256 | 8192 | 11 620.2 | 180.5 | 705 | (base) |
| 128 | 256 | 512 | row_split_reduce | 1 | 110 | 512 | 8192 | 15 088.0 | 278.0 | 543 | (base) |
| 128 | 512 | 1024 | row_split_reduce | 1 | 110 | 1024 | 8192 | 23 638.8 | 354.9 | 347 | (base) |
| 128 | 1024 | 2048 | row_split_reduce | 1 | 110 | 2048 | 8192 | 44 029.4 | 381.0 | 186 | (base) |
| 128 | 2048 | 4096 | row_split_reduce | 1 | 110 | 4096 | 8192 | 90 157.1 | 372.2 | 91 | (base) |

The field shapes: `2048 × 256` (R_t = 64, 512 B sticks) **0.62×** (k = 2 is 1.62× slower) and
`4 × 8 × 47 × 256` = `[1504, 256]` (R_t = 47) **0.74×** (1.35× slower).

### Regimes (`test_width_split_regimes`, this board)

| regime | R_t | W | k | Tensix cores | piece | row_split_reduce median ns | width_split_reduce median ns | speedup (3 runs) | test asserts |
|---|--:|--:|--:|---|--:|---|---|---|---|
| reduce_rm_helps_rt1_w2048_k4 | 1 | 2 048 | 4 | 1 → 4 | 1 024 B | 12 669.9 | 6 753.0 | 1.88× (1.87–1.88) | helps, `measured` BH 1.87–1.88× / WH 2.39–2.41× |
| reduce_rm_does_not_help_rt64_w256_k2 | 64 | 256 | 2 | 64 → 110 | 256 B | 8 128.6 | 13 227.2 | 0.61× (0.61–0.61) | does_not_help, `measured` BH 0.61× (skips on ≤ 65 Tensix cores) |
| reduce_rm_measure_rt64_w2048_k2 | 64 | 2 048 | 2 | 64 → 110 | 2 048 B | 48 776.0 | 44 854.0 | 1.09× (1.09–1.09) | measure (logged only; skips on ≤ 65 Tensix cores) |

### What the transfer count costs, isolated

- **A Tensix core's transfer count does not shrink with k.** It issues 32 reads + 32 writes per tile-row
  for any k; only their size shrinks. `R_t = 1, W = 256`: k = 1 / 2 / 4 = 4 823 / 4 896 / 4 870 ns while the
  tiles per Tensix core go 8 → 4 → 2. (TILE path, same tiles: `R_t = 1, Wt = 8`, k = 2 is 1.11×, because
  there the per-core reads halve with the tiles.)
- **Each extra DRAM transfer costs the grid ~1.1 ns.** Bytes held constant and one tile-row per Tensix core,
  `R_t = 47`, k = 1 → 2 (47 → 94 Tensix cores, 3 008 → 6 016 transfers): `W = 64` 5 456 → 8 900 ns, `W = 128`
  5 776 → 8 961 ns, **+1.14 and +1.06 ns per added transfer**. So small transfers run at ~0.9 G transfers/s across
  the grid at the margin (0.5–0.8 G/s averaged over a launch at R_t ≥ 47: the "Mxfer/s" column). At ~1.1 ns each, a
  transfer below ~450 B is count-bound against the ~420–435 GB/s DRAM ceiling.
- **The ROW_MAJOR baseline carries a larger fixed cost** than the TILE one: `R_t = 1, W = 64` 4.0 µs vs TILE
  `R_t = 1, Wt = 4` 2.0 µs (tilize + untilize, and one barrier per 32 sticks: compute cannot start a
  tile-row before all its 32 sticks arrived). Above it, ~150 ns per tile (`R_t = 1`, W = 1 024 → 2 048).

### Reading it
- **The split pays only where the TILE rule already says so, and later in W.** Tile-rows on ≤ 4 of 110
  Tensix cores: flat at 512 B sticks (0.98–0.99×), pays from 1 KB sticks (1.05–1.12×), 1.20–1.35× at 2 KB, 1.40–1.89× at
  4 KB. R_t = 16: pays from 2 KB sticks (1.14–1.27×), flat or worse at 1 KB (0.86–1.00×). The TILE path pays from
  Wt = 8 tiles (W = 256) at R_t = 1.
- **Tile-rows on ~half the grid or more (R_t = 47, 64): loses at every piece ≤ 512 B (0.39–0.94×)**; 1–2 KB pieces
  1.13–1.19× at R_t = 47, 0.99–1.10× at R_t = 64 (where k = 2 oversubscribes the grid).
- **k = 4 beats k = 2 only at R_t ≤ 4 with sticks ≥ 1 KB and at R_t = 16 with sticks ≥ 2 KB** (plus R_t = 47 with
  4 KB sticks: 1.19× vs 1.13×, on 108 oversubscribed Tensix cores).
