# Tensix rectangular all-reduce report

> **Historical record — read the ratio column carefully.** The first (Wormhole B0) table predates two changes:
> the variants `two_phase_reduce_mcast` / `two_stage_grid_reduce` have since been renamed to
> `reduce_scatter_mcast` / `tree_reduce_mcast` (renamed here too, so the names match the code),
> and the report's ratio column was anchored on `ring_push` — the SLOWEST method — where it is now
> `vs best`. The `vs ring push` numbers below are left exactly as measured and are NOT comparable
> to a `vs best` column from a current run.


box=bgd-lab-t3003-special-mstaletovic-for-reservation-40918  arch=Arch.WORMHOLE_B0  N=5 (median)  kernel-iters=10  num-tiles=6

| Placement | Group | Groups | Cores | Method | Median ns/all-reduce | Std / median | vs ring push |
|---|---:|---:|---:|---|---:|---:|---:|
| whole_rows | 1x8 | 8 | 64 | ring_push | 16908.2 | 1.6% | 1.00x |
| whole_rows | 1x8 | 8 | 64 | ring_pull | 17629.0 | 0.3% | 0.96x |
| whole_rows | 1x8 | 8 | 64 | unicast_all_gather | 22961.9 | 0.9% | 0.74x |
| whole_rows | 1x8 | 8 | 64 | mcast_all_gather | 8938.1 | 0.0% | 1.89x |
| whole_rows | 1x8 | 8 | 64 | reduce_root_mcast | 6178.9 | 1.4% | 2.74x |
| whole_rows | 1x8 | 8 | 64 | reduce_scatter_mcast | 3647.3 | 1.1% | 4.64x |
| whole_columns | 8x1 | 8 | 64 | ring_push | 17315.6 | 1.0% | 1.00x |
| whole_columns | 8x1 | 8 | 64 | ring_pull | 17699.2 | 0.3% | 0.98x |
| whole_columns | 8x1 | 8 | 64 | unicast_all_gather | 23140.9 | 0.8% | 0.75x |
| whole_columns | 8x1 | 8 | 64 | mcast_all_gather | 9283.9 | 0.4% | 1.87x |
| whole_columns | 8x1 | 8 | 64 | reduce_root_mcast | 6229.5 | 1.4% | 2.78x |
| whole_columns | 8x1 | 8 | 64 | reduce_scatter_mcast | 3664.3 | 0.7% | 4.73x |
| half_rows | 1x4 | 16 | 64 | ring_push | 8575.7 | 1.4% | 1.00x |
| half_rows | 1x4 | 16 | 64 | ring_pull | 7296.4 | 0.6% | 1.18x |
| half_rows | 1x4 | 16 | 64 | unicast_all_gather | 9384.7 | 0.2% | 0.91x |
| half_rows | 1x4 | 16 | 64 | mcast_all_gather | 8139.9 | 19.9% (noisy) | 1.05x |
| half_rows | 1x4 | 16 | 64 | reduce_root_mcast | 4004.9 | 0.2% | 2.14x |
| half_rows | 1x4 | 16 | 64 | reduce_scatter_mcast | 5505.0 | 16.8% (noisy) | 1.56x |
| two_rows | 2x8 | 4 | 64 | ring_push | 54182.1 | 3.6% | 1.00x |
| two_rows | 2x8 | 4 | 64 | ring_pull | 47771.6 | 0.5% | 1.13x |
| two_rows | 2x8 | 4 | 64 | unicast_all_gather | 58044.7 | 0.9% | 0.93x |
| two_rows | 2x8 | 4 | 64 | mcast_all_gather | 20547.6 | 2.6% | 2.64x |
| two_rows | 2x8 | 4 | 64 | reduce_root_mcast | 12324.6 | 3.2% | 4.40x |
| two_rows | 2x8 | 4 | 64 | reduce_scatter_mcast | 8364.3 | 9.8% (noisy) | 6.48x |

## Blackhole p150b 11x10 — bh-50-special-adamjanovic-for-reservation-188663

| stamp | value |
|---|---|
| arch / board | Blackhole p150b, compute grid 11×10 = 110 Tensix cores, AICLK 1350 MHz (`CHIP_FREQ[MHz]: 1350` in the profiler device-log header) |
| metric / method | ns per all-reduce from DEVICE KERNEL DURATION; interleaved A/B(/C) per cell, median (with [min–max] where shown) of the retained trials; every cell correctness-gated first |

Every Blackhole number in the README comes from this section or from [`report_bh_p150b_1d.md`](report_bh_p150b_1d.md)
(same box).

### Sweep (`test_tensix_all_reduce_device_perf`, `--variant all`)

Kernel-iters 1, 6 tiles per Tensix core, every placement packed across the grid as far as its group shape tiles it.

box=bh-50-special-adamjanovic-for-reservation-188663  arch=Arch.BLACKHOLE  N=5 (median)  kernel-iters=1  num-tiles=6

| Placement | Group | Groups | Cores | Method | Median ns/all-reduce | Std / median | vs best |
|---|---:|---:|---:|---|---:|---:|---:|
| whole_rows | 1x11 | 10 | 110 | reduce_scatter_mcast_flush | 2859.0 | 0.8% | 1.00x |
| whole_rows | 1x11 | 10 | 110 | reduce_scatter_mcast | 2957.0 | 0.3% | 0.97x |
| whole_rows | 1x11 | 10 | 110 | reduce_scatter_push_flush | 3028.0 | 0.4% | 0.94x |
| whole_rows | 1x11 | 10 | 110 | reduce_scatter_push | 3266.0 | 0.3% | 0.88x |
| whole_rows | 1x11 | 10 | 110 | tree_reduce_mcast | 3644.0 | 0.3% | 0.78x |
| whole_rows | 1x11 | 10 | 110 | reduce_root_mcast | 3646.0 | 0.5% | 0.78x |
| whole_rows | 1x11 | 10 | 110 | mcast_all_gather | 8393.0 | 0.2% | 0.34x |
| whole_rows | 1x11 | 10 | 110 | ring_pull | 10993.0 | 0.3% | 0.26x |
| whole_rows | 1x11 | 10 | 110 | ring_push | 11852.0 | 0.8% | 0.24x |
| whole_rows | 1x11 | 10 | 110 | unicast_all_gather | 17295.0 | 0.3% | 0.17x |
| whole_columns | 10x1 | 11 | 110 | reduce_scatter_mcast_flush | 2542.0 | 1.2% | 1.00x |
| whole_columns | 10x1 | 11 | 110 | reduce_scatter_mcast | 2631.0 | 1.0% | 0.97x |
| whole_columns | 10x1 | 11 | 110 | reduce_scatter_push_flush | 2704.0 | 0.5% | 0.94x |
| whole_columns | 10x1 | 11 | 110 | reduce_scatter_push | 2876.0 | 0.2% | 0.88x |
| whole_columns | 10x1 | 11 | 110 | reduce_root_mcast | 3175.0 | 0.5% | 0.80x |
| whole_columns | 10x1 | 11 | 110 | tree_reduce_mcast | 3181.0 | 0.4% | 0.80x |
| whole_columns | 10x1 | 11 | 110 | mcast_all_gather | 6520.0 | 0.2% | 0.39x |
| whole_columns | 10x1 | 11 | 110 | ring_pull | 9837.0 | 0.4% | 0.26x |
| whole_columns | 10x1 | 11 | 110 | ring_push | 10336.0 | 0.8% | 0.25x |
| whole_columns | 10x1 | 11 | 110 | unicast_all_gather | 14162.0 | 0.5% | 0.18x |
| half_rows | 1x5 | 20 | 100 | tree_reduce_mcast | 2696.0 | 0.7% | 1.00x |
| half_rows | 1x5 | 20 | 100 | reduce_root_mcast | 2699.0 | 0.9% | 1.00x |
| half_rows | 1x5 | 20 | 100 | reduce_scatter_mcast_flush | 2740.0 | 1.6% | 0.98x |
| half_rows | 1x5 | 20 | 100 | reduce_scatter_push_flush | 2807.0 | 1.9% | 0.96x |
| half_rows | 1x5 | 20 | 100 | reduce_scatter_mcast | 2854.0 | 1.2% | 0.94x |
| half_rows | 1x5 | 20 | 100 | reduce_scatter_push | 3081.0 | 0.6% | 0.88x |
| half_rows | 1x5 | 20 | 100 | ring_pull | 4557.0 | 0.7% | 0.59x |
| half_rows | 1x5 | 20 | 100 | ring_push | 5714.0 | 1.5% | 0.47x |
| half_rows | 1x5 | 20 | 100 | mcast_all_gather | 6444.0 | 15.4% (noisy) | 0.42x |
| half_rows | 1x5 | 20 | 100 | unicast_all_gather | 6953.0 | 2.5% | 0.39x |
| two_rows | 2x11 | 5 | 110 | tree_reduce_mcast | 5173.0 | 0.9% | 1.00x |
| two_rows | 2x11 | 5 | 110 | reduce_scatter_mcast | 6044.0 | 21.6% (noisy) | 0.86x |
| two_rows | 2x11 | 5 | 110 | reduce_scatter_push_flush | 6123.0 | 4.2% | 0.84x |
| two_rows | 2x11 | 5 | 110 | reduce_scatter_mcast_flush | 6407.0 | 10.3% (noisy) | 0.81x |
| two_rows | 2x11 | 5 | 110 | reduce_scatter_push | 6650.0 | 19.7% (noisy) | 0.78x |
| two_rows | 2x11 | 5 | 110 | reduce_root_mcast | 10562.0 | 25.6% (noisy) | 0.49x |
| two_rows | 2x11 | 5 | 110 | mcast_all_gather | 21561.0 | 3.8% | 0.24x |
| two_rows | 2x11 | 5 | 110 | ring_pull | 37388.0 | 0.5% | 0.14x |
| two_rows | 2x11 | 5 | 110 | ring_push | 42284.0 | 1.2% | 0.12x |
| two_rows | 2x11 | 5 | 110 | unicast_all_gather | 45459.0 | 1.6% | 0.11x |
| two_columns | 10x2 | 5 | 100 | tree_reduce_mcast | 4882.0 | 0.3% | 1.00x |
| two_columns | 10x2 | 5 | 100 | reduce_scatter_push | 6827.0 | 11.3% (noisy) | 0.72x |
| two_columns | 10x2 | 5 | 100 | reduce_scatter_mcast | 6933.0 | 14.9% (noisy) | 0.70x |
| two_columns | 10x2 | 5 | 100 | reduce_scatter_push_flush | 7387.0 | 19.6% (noisy) | 0.66x |
| two_columns | 10x2 | 5 | 100 | reduce_root_mcast | 8670.0 | 18.4% (noisy) | 0.56x |
| two_columns | 10x2 | 5 | 100 | reduce_scatter_mcast_flush | 9683.0 | 16.7% (noisy) | 0.50x |
| two_columns | 10x2 | 5 | 100 | ring_pull | 24135.0 | 1.5% | 0.20x |
| two_columns | 10x2 | 5 | 100 | ring_push | 30767.0 | 1.5% | 0.16x |
| two_columns | 10x2 | 5 | 100 | unicast_all_gather | 42831.0 | 1.4% | 0.11x |
| two_columns | 10x2 | 5 | 100 | mcast_all_gather | 66037.0 | 6.9% (noisy) | 0.07x |
| quad | 5x5 | 4 | 100 | reduce_scatter_mcast_flush | 4733.0 | 13.3% (noisy) | 1.00x |
| quad | 5x5 | 4 | 100 | reduce_scatter_mcast | 4778.0 | 6.8% (noisy) | 0.99x |
| quad | 5x5 | 4 | 100 | reduce_scatter_push_flush | 5064.0 | 1.4% | 0.93x |
| quad | 5x5 | 4 | 100 | tree_reduce_mcast | 5193.0 | 0.5% | 0.91x |
| quad | 5x5 | 4 | 100 | reduce_scatter_push | 5486.0 | 2.2% | 0.86x |
| quad | 5x5 | 4 | 100 | reduce_root_mcast | 8973.0 | 10.2% (noisy) | 0.53x |
| quad | 5x5 | 4 | 100 | ring_pull | 35524.0 | 2.6% | 0.13x |
| quad | 5x5 | 4 | 100 | ring_push | 42326.0 | 1.2% | 0.11x |
| quad | 5x5 | 4 | 100 | mcast_all_gather | 42521.0 | 13.3% (noisy) | 0.11x |
| quad | 5x5 | 4 | 100 | unicast_all_gather | 58573.0 | 1.2% | 0.08x |

### 2-D reducers: root vs reduce-scatter vs tree (a one-off probe, not checked in, built on the test's `_make_input` / `_runners` and `interleaved_ns`)

Kernel-iters 10, N=5 interleaved, ns per all-reduce, `Std / median` in parentheses. *Groups* = 1 (isolated) or
as many as the 11×10 grid holds (`2x8` and `8x2`: 5 groups = 80 Tensix cores; `4x4`: 4 groups = 64).

| Group | Groups | Tiles per Tensix core | `reduce_root_mcast` | `reduce_scatter_mcast` | `tree_reduce_mcast` | best |
|---:|---:|---:|---:|---:|---:|---|
| 2x8 | 1 | 6 | 4529.5 (0.7%) | **2299.2** (1.0%) | 3377.3 (0.4%) | reduce-scatter, 1.97x vs root |
| 8x2 | 1 | 6 | 4564.1 (0.4%) | **2371.6** (1.6%) | 3399.6 (0.1%) | reduce-scatter, 1.92x |
| 4x4 | 1 | 6 | 4571.2 (0.4%) | **2229.3** (0.5%) | 2874.0 (0.1%) | reduce-scatter, 2.05x |
| 2x8 | 1 | 1 | 1489.2 (0.3%) | 1960.8 (0.1%) | **1393.4** (0.1%) | tree, 1.07x vs root |
| 8x2 | 1 | 1 | 1529.9 (0.4%) | 1947.8 (0.1%) | **1358.9** (0.1%) | tree, 1.13x |
| 4x4 | 1 | 1 | 1544.3 (0.1%) | 1967.2 (0.1%) | **1261.2** (0.1%) | tree, 1.22x |
| 2x8 | 5 | 6 | 5221.0 (3.4%) | 5297.1 (4.2%) | **3642.4** (0.2%) | tree, 1.43x vs root |
| 8x2 | 5 | 6 | 5176.5 (17.0%, noisy) | 6201.0 (7.8%, noisy) | **3795.3** (0.7%) | tree, 1.36x |
| 4x4 | 4 | 6 | 4787.3 (2.4%) | 3761.2 (11.7%, noisy) | **3439.4** (0.3%) | tree, 1.39x |

### Regimes (`-k regimes`, three passes, median of 11 retained trials)

| Regime | Kernel-iters | Pass 1 baseline → lever ns | Pass 2 | Pass 3 | Speedup min–max |
|---|---:|---|---|---|---:|
| root → pull, `1x8` × 8 groups, 6 tiles | 10 | 2 571.4 → 1 803.1 | 2 571.8 → 1 798.6 | 2 572.7 → 1 801.5 | 1.43× |
| root → pull, `1x4` × 16 groups, 6 tiles | 10 | 1 812.1 → 2 553.2 | 1 809.4 → 2 394.6 | 1 809.3 → 2 509.5 | 0.71–0.76× |
| root → pull, `1x8` × 8 groups, 1 tile | 10 | 985.8 → 1 316.0 | 985.1 → 1 314.5 | 985.1 → 1 315.0 | 0.75× |
| root → pull, `4x4` × 1, 32 tiles | 10 | 20 016.4 → 4 863.2 | 20 020.3 → 4 857.3 | 20 018.2 → 4 947.6 | 4.05–4.12× |
| root → push, `1x8` × 1, 32 tiles | 1 | 10 892 → 8 373 | 10 898 → 8 397 | 10 899 → 8 389 | 1.30× |
| root → pull, whole row `1x11` × 1, 16 tiles (22 trials, pooled) | 10 | 7 784.4 → 7 303.6 | 7 783.7 → 7 354.8 | 7 784.2 → 7 366.4 | 1.06–1.07× |
| root → push, whole row `1x11` × 1, 16 tiles | 1 | 7 952 → 6 369 | 7 947 → 6 382 | 7 952 → 6 391 | 1.24–1.25× |
| push → push flush, `1x8` × 1, 1 tile | 1 | 1 499 → 1 281 | 1 501 → 1 283 | 1 496 → 1 272 | 1.17–1.18× |
| push → push flush, `1x8` × 1, 6 tiles | 1 | 2 602 → 2 373 | 2 596 → 2 387 | 2 578 → 2 368 | 1.09–1.10× |
| pull → pull flush, `1x8` × 1, 1 tile | 1 | 1 627 → 1 520 | 1 621 → 1 518 | 1 611 → 1 542 | 1.04–1.07× |
| push → push flush, `1x8` × 1, 32 tiles | 1 | 8 409 → 8 198 | 8 412 → 8 212 | 8 413 → 8 199 | 1.02–1.03× |
| pull → pull flush, `1x8` × 1, 32 tiles | 1 | 11 310 → 11 887 | 10 833 → 11 640 | 11 383 → 12 031 | 0.93–0.95× |

The whole-row pull regime missed its old `<= 1.0` bound (the 13-wide line it was set on lost 0.82×) on every
pass of the 11-wide line, first single passes 1.07–1.10×, pooled 1.06–1.07×: on `1x11` at 16 tiles the pull form
sits at the crossover, so the regime is `measure` (logged, not asserted) on BH.

### Signal after a flush instead of a barrier (`test_tensix_all_reduce_flush_sweep`)

Kernel-iters 1. *Groups* = 1 (isolated) or the shape packed across the grid.

box=bh-50-special-adamjanovic-for-reservation-188663  arch=Arch.BLACKHOLE  N=5 (median, interleaved)  CHIP_FREQ=1350.0 MHz (profiler log header)

| Group | Members | Groups | Tiles per Tensix core | Kernel-iters | Baseline | Baseline ns [min-max] | Lever | Lever ns [min-max] | Speedup |
|---|---:|---:|---:|---:|---|---|---|---|---:|
| 1x4 | 4 | 1 | 1 | 1 | reduce_scatter_mcast | 1386.0 [1351.0-1410.0] | reduce_scatter_mcast_flush | 1261.0 [1240.0-1287.0] | 1.099x |
| 1x4 | 4 | 1 | 1 | 1 | reduce_scatter_push | 1338.0 [1300.0-1359.0] | reduce_scatter_push_flush | 1080.0 [1053.0-1113.0] | 1.239x |
| 1x4 | 4 | 1 | 6 | 1 | reduce_scatter_mcast | 1808.0 [1787.0-1851.0] | reduce_scatter_mcast_flush | 1709.0 [1670.0-1751.0] | 1.058x |
| 1x4 | 4 | 1 | 6 | 1 | reduce_scatter_push | 1984.0 [1950.0-2018.0] | reduce_scatter_push_flush | 1733.0 [1707.0-1761.0] | 1.145x |
| 1x4 | 4 | 1 | 32 | 1 | reduce_scatter_mcast | 4702.0 [4667.0-4750.0] | reduce_scatter_mcast_flush | 4610.0 [4550.0-4650.0] | 1.020x |
| 1x4 | 4 | 1 | 32 | 1 | reduce_scatter_push | 5583.0 [5558.0-5589.0] | reduce_scatter_push_flush | 5330.0 [5310.0-5393.0] | 1.047x |
| 1x4 | 4 | 20 | 1 | 1 | reduce_scatter_mcast | 1718.0 [1677.0-1955.0] | reduce_scatter_mcast_flush | 1590.0 [1553.0-1644.0] | 1.081x |
| 1x4 | 4 | 20 | 1 | 1 | reduce_scatter_push | 1739.0 [1686.0-1776.0] | reduce_scatter_push_flush | 1509.0 [1485.0-1515.0] | 1.152x |
| 1x4 | 4 | 20 | 6 | 1 | reduce_scatter_mcast | 2606.0 [2510.0-2627.0] | reduce_scatter_mcast_flush | 2469.0 [2414.0-2520.0] | 1.055x |
| 1x4 | 4 | 20 | 6 | 1 | reduce_scatter_push | 2735.0 [2585.0-2790.0] | reduce_scatter_push_flush | 2487.0 [2393.0-2530.0] | 1.100x |
| 1x4 | 4 | 20 | 32 | 1 | reduce_scatter_mcast | 11293.0 [11168.0-11483.0] | reduce_scatter_mcast_flush | 11573.0 [11113.0-12678.0] | 0.976x |
| 1x4 | 4 | 20 | 32 | 1 | reduce_scatter_push | 8556.0 [8547.0-8567.0] | reduce_scatter_push_flush | 8233.0 [8207.0-8260.0] | 1.039x |
| 1x8 | 8 | 1 | 1 | 1 | reduce_scatter_mcast | 1623.0 [1592.0-1673.0] | reduce_scatter_mcast_flush | 1549.0 [1515.0-1569.0] | 1.048x |
| 1x8 | 8 | 1 | 1 | 1 | reduce_scatter_push | 1513.0 [1507.0-1526.0] | reduce_scatter_push_flush | 1270.0 [1259.0-1310.0] | 1.191x |
| 1x8 | 8 | 1 | 6 | 1 | reduce_scatter_mcast | 2370.0 [2264.0-2398.0] | reduce_scatter_mcast_flush | 2270.0 [2246.0-2301.0] | 1.044x |
| 1x8 | 8 | 1 | 6 | 1 | reduce_scatter_push | 2594.0 [2573.0-2646.0] | reduce_scatter_push_flush | 2390.0 [2352.0-2433.0] | 1.085x |
| 1x8 | 8 | 1 | 32 | 1 | reduce_scatter_mcast | 12330.0 [10843.0-12722.0] | reduce_scatter_mcast_flush | 11619.0 [9776.0-12847.0] | 1.061x |
| 1x8 | 8 | 1 | 32 | 1 | reduce_scatter_push | 8389.0 [8374.0-8425.0] | reduce_scatter_push_flush | 8264.0 [8139.0-8309.0] | 1.015x |
| 1x8 | 8 | 10 | 1 | 1 | reduce_scatter_mcast | 1633.0 [1608.0-1653.0] | reduce_scatter_mcast_flush | 1493.0 [1479.0-1530.0] | 1.094x |
| 1x8 | 8 | 10 | 1 | 1 | reduce_scatter_push | 1575.0 [1559.0-1590.0] | reduce_scatter_push_flush | 1334.0 [1319.0-1339.0] | 1.181x |
| 1x8 | 8 | 10 | 6 | 1 | reduce_scatter_mcast | 2390.0 [2350.0-2433.0] | reduce_scatter_mcast_flush | 2279.0 [2250.0-2291.0] | 1.049x |
| 1x8 | 8 | 10 | 6 | 1 | reduce_scatter_push | 2680.0 [2660.0-2707.0] | reduce_scatter_push_flush | 2439.0 [2413.0-2463.0] | 1.099x |
| 1x8 | 8 | 10 | 32 | 1 | reduce_scatter_mcast | 14104.0 [13713.0-14997.0] | reduce_scatter_mcast_flush | 14221.0 [13978.0-14546.0] | 0.992x |
| 1x8 | 8 | 10 | 32 | 1 | reduce_scatter_push | 8574.0 [8545.0-8580.0] | reduce_scatter_push_flush | 8332.0 [8270.0-8368.0] | 1.029x |
| 1x11 | 11 | 1 | 1 | 1 | reduce_scatter_mcast | 1821.0 [1781.0-1890.0] | reduce_scatter_mcast_flush | 1740.0 [1725.0-1760.0] | 1.047x |
| 1x11 | 11 | 1 | 1 | 1 | reduce_scatter_push | 1659.0 [1653.0-1671.0] | reduce_scatter_push_flush | 1432.0 [1430.0-1468.0] | 1.159x |
| 1x11 | 11 | 1 | 6 | 1 | reduce_scatter_mcast | 2956.0 [2912.0-2970.0] | reduce_scatter_mcast_flush | 2855.0 [2804.0-2945.0] | 1.035x |
| 1x11 | 11 | 1 | 6 | 1 | reduce_scatter_push | 3152.0 [3142.0-3270.0] | reduce_scatter_push_flush | 2966.0 [2941.0-3011.0] | 1.063x |
| 1x11 | 11 | 1 | 32 | 1 | reduce_scatter_mcast | 11952.0 [10896.0-12727.0] | reduce_scatter_mcast_flush | 11503.0 [10841.0-12629.0] | 1.039x |
| 1x11 | 11 | 1 | 32 | 1 | reduce_scatter_push | 11041.0 [10988.0-11103.0] | reduce_scatter_push_flush | 10770.0 [10737.0-10844.0] | 1.025x |
| 1x11 | 11 | 10 | 1 | 1 | reduce_scatter_mcast | 1852.0 [1812.0-1859.0] | reduce_scatter_mcast_flush | 1740.0 [1723.0-1758.0] | 1.064x |
| 1x11 | 11 | 10 | 1 | 1 | reduce_scatter_push | 1751.0 [1706.0-1764.0] | reduce_scatter_push_flush | 1519.0 [1496.0-1527.0] | 1.153x |
| 1x11 | 11 | 10 | 6 | 1 | reduce_scatter_mcast | 2952.0 [2936.0-3001.0] | reduce_scatter_mcast_flush | 2861.0 [2808.0-2878.0] | 1.032x |
| 1x11 | 11 | 10 | 6 | 1 | reduce_scatter_push | 3248.0 [3210.0-3275.0] | reduce_scatter_push_flush | 3020.0 [2994.0-3032.0] | 1.075x |
| 1x11 | 11 | 10 | 32 | 1 | reduce_scatter_mcast | 13443.0 [13189.0-14506.0] | reduce_scatter_mcast_flush | 13496.0 [13216.0-14110.0] | 0.996x |
| 1x11 | 11 | 10 | 32 | 1 | reduce_scatter_push | 11153.0 [11123.0-11329.0] | reduce_scatter_push_flush | 10914.0 [10845.0-10993.0] | 1.022x |
| 10x1 | 10 | 1 | 1 | 1 | reduce_scatter_mcast | 1468.0 [1441.0-1481.0] | reduce_scatter_mcast_flush | 1415.0 [1360.0-1435.0] | 1.037x |
| 10x1 | 10 | 1 | 1 | 1 | reduce_scatter_push | 1420.0 [1406.0-1464.0] | reduce_scatter_push_flush | 1239.0 [1233.0-1270.0] | 1.146x |
| 10x1 | 10 | 1 | 6 | 1 | reduce_scatter_mcast | 2414.0 [2369.0-2441.0] | reduce_scatter_mcast_flush | 2350.0 [2344.0-2373.0] | 1.027x |
| 10x1 | 10 | 1 | 6 | 1 | reduce_scatter_push | 2812.0 [2787.0-2874.0] | reduce_scatter_push_flush | 2655.0 [2635.0-2733.0] | 1.059x |
| 10x1 | 10 | 1 | 32 | 1 | reduce_scatter_mcast | 9904.0 [9841.0-11631.0] | reduce_scatter_mcast_flush | 9644.0 [8809.0-10970.0] | 1.027x |
| 10x1 | 10 | 1 | 32 | 1 | reduce_scatter_push | 10179.0 [10167.0-10231.0] | reduce_scatter_push_flush | 10032.0 [9963.0-10087.0] | 1.015x |
| 10x1 | 10 | 11 | 1 | 1 | reduce_scatter_mcast | 1669.0 [1636.0-1680.0] | reduce_scatter_mcast_flush | 1604.0 [1543.0-1627.0] | 1.041x |
| 10x1 | 10 | 11 | 1 | 1 | reduce_scatter_push | 1490.0 [1471.0-1509.0] | reduce_scatter_push_flush | 1321.0 [1300.0-1331.0] | 1.128x |
| 10x1 | 10 | 11 | 6 | 1 | reduce_scatter_mcast | 2593.0 [2542.0-2920.0] | reduce_scatter_mcast_flush | 2550.0 [2524.0-2613.0] | 1.017x |
| 10x1 | 10 | 11 | 6 | 1 | reduce_scatter_push | 2865.0 [2835.0-2904.0] | reduce_scatter_push_flush | 2704.0 [2672.0-2759.0] | 1.060x |
| 10x1 | 10 | 11 | 32 | 1 | reduce_scatter_mcast | 11363.0 [10797.0-13057.0] | reduce_scatter_mcast_flush | 11813.0 [10891.0-12181.0] | 0.962x |
| 10x1 | 10 | 11 | 32 | 1 | reduce_scatter_push | 10352.0 [10342.0-10390.0] | reduce_scatter_push_flush | 10236.0 [10197.0-10271.0] | 1.011x |
| 2x11 | 22 | 1 | 1 | 1 | reduce_scatter_mcast | 2536.0 [2498.0-2563.0] | reduce_scatter_mcast_flush | 2332.0 [2329.0-2364.0] | 1.087x |
| 2x11 | 22 | 1 | 1 | 1 | reduce_scatter_push | 2401.0 [2379.0-2430.0] | reduce_scatter_push_flush | 2074.0 [2046.0-2081.0] | 1.158x |
| 2x11 | 22 | 1 | 6 | 1 | reduce_scatter_mcast | 3642.0 [3591.0-3725.0] | reduce_scatter_mcast_flush | 3463.0 [3396.0-3486.0] | 1.052x |
| 2x11 | 22 | 1 | 6 | 1 | reduce_scatter_push | 3691.0 [3685.0-3784.0] | reduce_scatter_push_flush | 3411.0 [3372.0-3433.0] | 1.082x |
| 2x11 | 22 | 1 | 32 | 1 | reduce_scatter_mcast | 18007.0 [17453.0-18183.0] | reduce_scatter_mcast_flush | 17635.0 [17082.0-17957.0] | 1.021x |
| 2x11 | 22 | 1 | 32 | 1 | reduce_scatter_push | 12027.0 [11983.0-12116.0] | reduce_scatter_push_flush | 11629.0 [11551.0-11641.0] | 1.034x |
| 2x11 | 22 | 5 | 1 | 1 | reduce_scatter_mcast | 5590.0 [4525.0-5890.0] | reduce_scatter_mcast_flush | 4410.0 [4153.0-5322.0] | 1.268x |
| 2x11 | 22 | 5 | 1 | 1 | reduce_scatter_push | 4410.0 [4268.0-5076.0] | reduce_scatter_push_flush | 3707.0 [3644.0-3859.0] | 1.190x |
| 2x11 | 22 | 5 | 6 | 1 | reduce_scatter_mcast | 6729.0 [6332.0-7135.0] | reduce_scatter_mcast_flush | 7022.0 [6566.0-10190.0] | 0.958x |
| 2x11 | 22 | 5 | 6 | 1 | reduce_scatter_push | 6402.0 [6349.0-7901.0] | reduce_scatter_push_flush | 6809.0 [6395.0-9496.0] | 0.940x |
| 2x11 | 22 | 5 | 32 | 1 | reduce_scatter_mcast | 26899.0 [24977.0-28868.0] | reduce_scatter_mcast_flush | 28104.0 [24847.0-29138.0] | 0.957x |
| 2x11 | 22 | 5 | 32 | 1 | reduce_scatter_push | 21521.0 [18539.0-28030.0] | reduce_scatter_push_flush | 19210.0 [18066.0-20610.0] | 1.120x |

### Root reduction vs reduce-scatter, large payloads (`test_tensix_all_reduce_boundary_sweep`)

Kernel-iters 10, baseline `reduce_root_mcast`, lever `reduce_scatter_mcast` (pull). "does not fit" = the CB
allocation clashes with L1 at that size. 256 tiles per Tensix core fits neither variant on any shape.

box=bh-50-special-adamjanovic-for-reservation-188663  arch=Arch.BLACKHOLE  N=5 (median, interleaved)  CHIP_FREQ=1350.0 MHz (profiler log header)

| Group | Members | Groups | Tiles per Tensix core | Kernel-iters | Baseline | Baseline ns [min-max] | Lever | Lever ns [min-max] | Speedup |
|---|---:|---:|---:|---:|---|---|---|---|---:|
| 1x8 | 8 | 1 | 8 | 10 | reduce_root_mcast | 3177.0 [3173.7-3208.0] | reduce_scatter_mcast | 1911.5 [1889.7-1917.4] | 1.662x |
| 1x8 | 8 | 1 | 16 | 10 | reduce_root_mcast | 5722.2 [5680.3-5728.5] | reduce_scatter_mcast | 3426.3 [3388.1-3737.3] | 1.670x |
| 1x8 | 8 | 1 | 24 | 10 | reduce_root_mcast | 8210.3 [8201.4-8262.7] | reduce_scatter_mcast | 6234.5 [5730.8-6470.4] | 1.317x |
| 1x8 | 8 | 1 | 32 | 10 | reduce_root_mcast | 10782.7 [10722.1-10785.4] | reduce_scatter_mcast | 9509.7 [8874.2-10552.8] | 1.134x |
| 1x8 | 8 | 1 | 48 | 10 | reduce_root_mcast | 15774.7 [15768.7-15780.7] | reduce_scatter_mcast | 14995.4 [13638.2-17028.2] | 1.052x |
| 1x8 | 8 | 1 | 64 | 10 | reduce_root_mcast | 20894.4 [20821.9-20907.3] | reduce_scatter_mcast | 17344.4 [15447.8-19567.0] | 1.205x |
| 1x8 | 8 | 1 | 128 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 27996.4 [26545.8-29066.1] | - |
| 1x8 | 8 | 1 | 256 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | does not fit (L1) | - |
| 1x8 | 8 | 10 | 8 | 10 | reduce_root_mcast | 3189.3 [3186.0-3213.9] | reduce_scatter_mcast | 1954.5 [1941.1-1986.9] | 1.632x |
| 1x8 | 8 | 10 | 16 | 10 | reduce_root_mcast | 5688.3 [5686.7-5732.1] | reduce_scatter_mcast | 3572.4 [3548.8-3689.0] | 1.592x |
| 1x8 | 8 | 10 | 24 | 10 | reduce_root_mcast | 8217.6 [8215.0-8223.2] | reduce_scatter_mcast | 6734.7 [6503.0-7296.4] | 1.220x |
| 1x8 | 8 | 10 | 32 | 10 | reduce_root_mcast | 10788.8 [10733.5-10792.0] | reduce_scatter_mcast | 10970.5 [10400.7-11510.6] | 0.983x |
| 1x8 | 8 | 10 | 48 | 10 | reduce_root_mcast | 15787.3 [15784.7-15855.7] | reduce_scatter_mcast | 17048.4 [16615.6-18153.6] | 0.926x |
| 1x8 | 8 | 10 | 64 | 10 | reduce_root_mcast | 20908.0 [20835.4-20910.7] | reduce_scatter_mcast | 19866.7 [18547.9-20400.9] | 1.052x |
| 1x8 | 8 | 10 | 128 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 29741.0 [29314.0-30361.6] | - |
| 1x8 | 8 | 10 | 256 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | does not fit (L1) | - |
| 1x11 | 11 | 1 | 8 | 10 | reduce_root_mcast | 4260.0 [4254.2-4293.4] | reduce_scatter_mcast | 2499.8 [2444.2-2566.6] | 1.704x |
| 1x11 | 11 | 1 | 16 | 10 | reduce_root_mcast | 7784.4 [7781.8-7788.8] | reduce_scatter_mcast | 6983.3 [6469.4-8155.5] | 1.115x |
| 1x11 | 11 | 1 | 24 | 10 | reduce_root_mcast | 11361.6 [11360.4-11435.6] | reduce_scatter_mcast | 12294.1 [11707.6-14190.2] | 0.924x |
| 1x11 | 11 | 1 | 32 | 10 | reduce_root_mcast | 14920.9 [14913.8-15013.7] | reduce_scatter_mcast | 17157.3 [16255.9-18423.5] | 0.870x |
| 1x11 | 11 | 1 | 48 | 10 | reduce_root_mcast | 22078.1 [22074.6-22169.0] | reduce_scatter_mcast | 25143.3 [22114.4-26515.9] | 0.878x |
| 1x11 | 11 | 1 | 64 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 29063.7 [25897.5-31065.3] | - |
| 1x11 | 11 | 1 | 128 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 42625.7 [41148.1-45379.6] | - |
| 1x11 | 11 | 1 | 256 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | does not fit (L1) | - |
| 1x11 | 11 | 10 | 8 | 10 | reduce_root_mcast | 4266.2 [4264.4-4307.3] | reduce_scatter_mcast | 2658.2 [2633.6-2729.9] | 1.605x |
| 1x11 | 11 | 10 | 16 | 10 | reduce_root_mcast | 7794.7 [7791.9-7797.2] | reduce_scatter_mcast | 8988.7 [8386.7-9096.1] | 0.867x |
| 1x11 | 11 | 10 | 24 | 10 | reduce_root_mcast | 11373.3 [11369.0-11441.1] | reduce_scatter_mcast | 13688.0 [13241.9-13865.1] | 0.831x |
| 1x11 | 11 | 10 | 32 | 10 | reduce_root_mcast | 14930.3 [14927.1-15018.5] | reduce_scatter_mcast | 18829.6 [18449.0-19274.3] | 0.793x |
| 1x11 | 11 | 10 | 48 | 10 | reduce_root_mcast | 22084.0 [22078.9-22181.9] | reduce_scatter_mcast | 27051.4 [25221.0-27655.8] | 0.816x |
| 1x11 | 11 | 10 | 64 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 32394.4 [31778.7-33682.6] | - |
| 1x11 | 11 | 10 | 128 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 45115.3 [44687.1-48376.2] | - |
| 1x11 | 11 | 10 | 256 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | does not fit (L1) | - |
| 10x1 | 10 | 1 | 8 | 10 | reduce_root_mcast | 3693.0 [3689.3-3697.7] | reduce_scatter_mcast | 2219.6 [2193.2-2268.1] | 1.664x |
| 10x1 | 10 | 1 | 16 | 10 | reduce_root_mcast | 6741.9 [6737.0-6788.4] | reduce_scatter_mcast | 6873.6 [5594.1-7319.9] | 0.981x |
| 10x1 | 10 | 1 | 24 | 10 | reduce_root_mcast | 9826.2 [9823.6-9828.5] | reduce_scatter_mcast | 12305.6 [12167.2-12852.7] | 0.799x |
| 10x1 | 10 | 1 | 32 | 10 | reduce_root_mcast | 12915.9 [12913.8-12918.1] | reduce_scatter_mcast | 15099.6 [14801.0-16032.6] | 0.855x |
| 10x1 | 10 | 1 | 48 | 10 | reduce_root_mcast | 19093.9 [19085.8-19100.7] | reduce_scatter_mcast | 21745.5 [20265.0-22174.8] | 0.878x |
| 10x1 | 10 | 1 | 64 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 24831.9 [22076.0-26024.7] | - |
| 10x1 | 10 | 1 | 128 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 38227.8 [35875.7-40417.9] | - |
| 10x1 | 10 | 1 | 256 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | does not fit (L1) | - |
| 10x1 | 10 | 11 | 8 | 10 | reduce_root_mcast | 3699.5 [3698.1-3723.8] | reduce_scatter_mcast | 2306.4 [2286.0-2363.8] | 1.604x |
| 10x1 | 10 | 11 | 16 | 10 | reduce_root_mcast | 6753.4 [6749.8-6799.3] | reduce_scatter_mcast | 7289.7 [6642.4-7575.6] | 0.926x |
| 10x1 | 10 | 11 | 24 | 10 | reduce_root_mcast | 9841.2 [9839.6-9843.6] | reduce_scatter_mcast | 12881.7 [12525.7-13417.9] | 0.764x |
| 10x1 | 10 | 11 | 32 | 10 | reduce_root_mcast | 12928.9 [12925.9-13001.4] | reduce_scatter_mcast | 16809.9 [16474.7-17062.3] | 0.769x |
| 10x1 | 10 | 11 | 48 | 10 | reduce_root_mcast | 19107.3 [19103.6-19171.0] | reduce_scatter_mcast | 23582.5 [23157.9-25297.4] | 0.810x |
| 10x1 | 10 | 11 | 64 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 25730.4 [25439.6-27783.8] | - |
| 10x1 | 10 | 11 | 128 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 39126.7 [37828.3-39515.8] | - |
| 10x1 | 10 | 11 | 256 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | does not fit (L1) | - |
| 2x8 | 16 | 1 | 8 | 10 | reduce_root_mcast | 5693.7 [5683.3-5750.8] | reduce_scatter_mcast | 2469.0 [2412.1-2508.4] | 2.306x |
| 2x8 | 16 | 1 | 16 | 10 | reduce_root_mcast | 10410.4 [10402.0-10531.9] | reduce_scatter_mcast | 3583.1 [3508.7-3605.1] | 2.905x |
| 2x8 | 16 | 1 | 24 | 10 | reduce_root_mcast | 15135.6 [15132.4-15141.8] | reduce_scatter_mcast | 6595.6 [6171.9-6899.2] | 2.295x |
| 2x8 | 16 | 1 | 32 | 10 | reduce_root_mcast | 19851.6 [19839.4-19856.7] | reduce_scatter_mcast | 9052.4 [8653.6-10194.7] | 2.193x |
| 2x8 | 16 | 1 | 48 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 15730.7 [14816.1-17099.0] | - |
| 2x8 | 16 | 1 | 64 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 23260.0 [22369.3-23506.2] | - |
| 2x8 | 16 | 1 | 128 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 50587.9 [48409.7-51963.2] | - |
| 2x8 | 16 | 1 | 256 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | does not fit (L1) | - |
| 2x8 | 16 | 5 | 8 | 10 | reduce_root_mcast | 6498.7 [6394.7-6678.9] | reduce_scatter_mcast | 5808.1 [5489.0-9727.5] | 1.119x |
| 2x8 | 16 | 5 | 16 | 10 | reduce_root_mcast | 11770.6 [11434.6-12095.2] | reduce_scatter_mcast | 7459.9 [7213.1-9081.3] | 1.578x |
| 2x8 | 16 | 5 | 24 | 10 | reduce_root_mcast | 17570.1 [16903.8-17812.4] | reduce_scatter_mcast | 11049.1 [10924.3-13406.1] | 1.590x |
| 2x8 | 16 | 5 | 32 | 10 | reduce_root_mcast | 22912.5 [21723.3-26841.5] | reduce_scatter_mcast | 16733.6 [14910.0-17032.9] | 1.369x |
| 2x8 | 16 | 5 | 48 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 25184.5 [24727.9-26332.2] | - |
| 2x8 | 16 | 5 | 64 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 35886.8 [33801.2-37837.8] | - |
| 2x8 | 16 | 5 | 128 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 73777.3 [69576.9-75585.6] | - |
| 2x8 | 16 | 5 | 256 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | does not fit (L1) | - |
| 4x4 | 16 | 1 | 8 | 10 | reduce_root_mcast | 5736.1 [5732.9-5740.2] | reduce_scatter_mcast | 2317.6 [2282.7-2346.7] | 2.475x |
| 4x4 | 16 | 1 | 16 | 10 | reduce_root_mcast | 10482.6 [10478.4-10535.3] | reduce_scatter_mcast | 2813.8 [2752.5-2831.4] | 3.725x |
| 4x4 | 16 | 1 | 24 | 10 | reduce_root_mcast | 15256.7 [15247.8-15336.1] | reduce_scatter_mcast | 3827.4 [3816.0-4102.1] | 3.986x |
| 4x4 | 16 | 1 | 32 | 10 | reduce_root_mcast | 20022.3 [20008.9-20025.5] | reduce_scatter_mcast | 4799.0 [4671.6-4812.1] | 4.172x |
| 4x4 | 16 | 1 | 48 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 7067.6 [6822.7-7268.7] | - |
| 4x4 | 16 | 1 | 64 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 9507.0 [9161.9-10079.8] | - |
| 4x4 | 16 | 1 | 128 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 20076.9 [19119.3-22627.3] | - |
| 4x4 | 16 | 1 | 256 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | does not fit (L1) | - |
| 4x4 | 16 | 4 | 8 | 10 | reduce_root_mcast | 6007.1 [5988.2-7215.7] | reduce_scatter_mcast | 4059.9 [3821.9-4464.9] | 1.480x |
| 4x4 | 16 | 4 | 16 | 10 | reduce_root_mcast | 10831.0 [10775.8-10903.1] | reduce_scatter_mcast | 6040.0 [5803.9-7197.6] | 1.793x |
| 4x4 | 16 | 4 | 24 | 10 | reduce_root_mcast | 15782.7 [15690.7-15941.9] | reduce_scatter_mcast | 10191.0 [9133.3-11791.0] | 1.549x |
| 4x4 | 16 | 4 | 32 | 10 | reduce_root_mcast | 20613.3 [20493.5-22041.8] | reduce_scatter_mcast | 12638.2 [11751.7-16069.6] | 1.631x |
| 4x4 | 16 | 4 | 48 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 21922.8 [19773.6-22579.3] | - |
| 4x4 | 16 | 4 | 64 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 31782.7 [30344.1-33222.1] | - |
| 4x4 | 16 | 4 | 128 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 74634.8 [70101.1-76082.4] | - |
| 4x4 | 16 | 4 | 256 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | does not fit (L1) | - |
| 2x11 | 22 | 1 | 8 | 10 | reduce_root_mcast | 7454.2 [7428.9-7545.0] | reduce_scatter_mcast | 3038.6 [2975.6-3083.4] | 2.453x |
| 2x11 | 22 | 1 | 16 | 10 | reduce_root_mcast | 14001.1 [13807.3-14002.8] | reduce_scatter_mcast | 7512.4 [7035.1-8588.4] | 1.864x |
| 2x11 | 22 | 1 | 24 | 10 | reduce_root_mcast | 20195.8 [20192.9-20272.1] | reduce_scatter_mcast | 12722.7 [10830.7-13558.4] | 1.587x |
| 2x11 | 22 | 1 | 32 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 17325.3 [15903.2-17938.8] | - |
| 2x11 | 22 | 1 | 48 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 30390.7 [27649.3-31246.7] | - |
| 2x11 | 22 | 1 | 64 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 43496.4 [42278.1-44216.9] | - |
| 2x11 | 22 | 1 | 128 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 83917.1 [79275.2-84171.0] | - |
| 2x11 | 22 | 1 | 256 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | does not fit (L1) | - |
| 2x11 | 22 | 5 | 8 | 10 | reduce_root_mcast | 8304.9 [8042.6-8532.4] | reduce_scatter_mcast | 7490.5 [6829.5-8772.3] | 1.109x |
| 2x11 | 22 | 5 | 16 | 10 | reduce_root_mcast | 15664.7 [14813.0-15821.7] | reduce_scatter_mcast | 12628.7 [11607.3-13648.7] | 1.240x |
| 2x11 | 22 | 5 | 24 | 10 | reduce_root_mcast | 21615.9 [21578.2-22506.9] | reduce_scatter_mcast | 17739.2 [16516.4-18219.6] | 1.219x |
| 2x11 | 22 | 5 | 32 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 21501.9 [20796.2-22562.1] | - |
| 2x11 | 22 | 5 | 48 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 37403.7 [37022.2-38221.6] | - |
| 2x11 | 22 | 5 | 64 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 50448.9 [49633.5-55617.5] | - |
| 2x11 | 22 | 5 | 128 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 121870.6 [119042.2-124070.0] | - |
| 2x11 | 22 | 5 | 256 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | does not fit (L1) | - |
| 5x5 | 25 | 1 | 8 | 10 | reduce_root_mcast | 8566.1 [8559.5-8568.9] | reduce_scatter_mcast | 2797.0 [2772.7-2861.3] | 3.063x |
| 5x5 | 25 | 1 | 16 | 10 | reduce_root_mcast | 16031.7 [16020.2-16152.8] | reduce_scatter_mcast | 3639.6 [3455.0-3668.7] | 4.405x |
| 5x5 | 25 | 1 | 24 | 10 | reduce_root_mcast | 23503.9 [23490.0-23664.5] | reduce_scatter_mcast | 4771.8 [4481.6-4909.7] | 4.926x |
| 5x5 | 25 | 1 | 32 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 6367.5 [6271.0-6593.3] | - |
| 5x5 | 25 | 1 | 48 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 10539.2 [10023.6-10718.1] | - |
| 5x5 | 25 | 1 | 64 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 13498.1 [12742.2-14844.8] | - |
| 5x5 | 25 | 1 | 128 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 29694.3 [28347.1-31964.7] | - |
| 5x5 | 25 | 1 | 256 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | does not fit (L1) | - |
| 5x5 | 25 | 4 | 8 | 10 | reduce_root_mcast | 8917.1 [8820.9-8920.3] | reduce_scatter_mcast | 5090.0 [4660.7-5139.6] | 1.752x |
| 5x5 | 25 | 4 | 16 | 10 | reduce_root_mcast | 16537.0 [16291.8-16748.6] | reduce_scatter_mcast | 8913.5 [8211.6-10138.7] | 1.855x |
| 5x5 | 25 | 4 | 24 | 10 | reduce_root_mcast | 24059.5 [23906.6-24217.4] | reduce_scatter_mcast | 14089.9 [13109.8-14156.0] | 1.708x |
| 5x5 | 25 | 4 | 32 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 22214.4 [20239.1-24185.9] | - |
| 5x5 | 25 | 4 | 48 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 36444.3 [33803.8-38442.4] | - |
| 5x5 | 25 | 4 | 64 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 54869.9 [52621.0-62347.3] | - |
| 5x5 | 25 | 4 | 128 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 120124.4 [115875.2-129156.8] | - |
| 5x5 | 25 | 4 | 256 | 10 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | does not fit (L1) | - |

Same sweep at kernel-iters 1 (latency), isolated groups, with the push form as a second lever (push is only
meaningful at kernel-iters 1; see README *Push or pull the gather?*). `AR_BOUNDARY_KERNEL_ITERS=1
AR_BOUNDARY_GROUPINGS=isolated AR_BOUNDARY_LEVERS=reduce_scatter_mcast,reduce_scatter_push
AR_BOUNDARY_TILES=8,16,24,32,48,64,128`:

box=bh-50-special-adamjanovic-for-reservation-188663  arch=Arch.BLACKHOLE  N=5 (median, interleaved)  CHIP_FREQ=1350.0 MHz (profiler log header)

| Group | Members | Groups | Tiles per Tensix core | Kernel-iters | Baseline | Baseline ns [min-max] | Lever | Lever ns [min-max] | Speedup |
|---|---:|---:|---:|---:|---|---|---|---|---:|
| 1x8 | 8 | 1 | 8 | 1 | reduce_root_mcast | 3344.0 [3332.0-3364.0] | reduce_scatter_mcast | 2487.0 [2410.0-2649.0] | 1.345x |
| 1x8 | 8 | 1 | 8 | 1 | reduce_root_mcast | 3344.0 [3332.0-3364.0] | reduce_scatter_push | 3023.0 [3013.0-3045.0] | 1.106x |
| 1x8 | 8 | 1 | 16 | 1 | reduce_root_mcast | 5852.0 [5827.0-5877.0] | reduce_scatter_mcast | 4059.0 [3821.0-4120.0] | 1.442x |
| 1x8 | 8 | 1 | 16 | 1 | reduce_root_mcast | 5852.0 [5827.0-5877.0] | reduce_scatter_push | 4856.0 [4816.0-4891.0] | 1.205x |
| 1x8 | 8 | 1 | 24 | 1 | reduce_root_mcast | 8370.0 [8362.0-8427.0] | reduce_scatter_mcast | 7209.0 [6554.0-7953.0] | 1.161x |
| 1x8 | 8 | 1 | 24 | 1 | reduce_root_mcast | 8370.0 [8362.0-8427.0] | reduce_scatter_push | 6652.0 [6607.0-6757.0] | 1.258x |
| 1x8 | 8 | 1 | 32 | 1 | reduce_root_mcast | 10890.0 [10878.0-10901.0] | reduce_scatter_mcast | 10656.0 [9244.0-12281.0] | 1.022x |
| 1x8 | 8 | 1 | 32 | 1 | reduce_root_mcast | 10890.0 [10878.0-10901.0] | reduce_scatter_push | 8407.0 [8387.0-8436.0] | 1.295x |
| 1x8 | 8 | 1 | 48 | 1 | reduce_root_mcast | 15955.0 [15930.0-15997.0] | reduce_scatter_mcast | 10439.0 [10021.0-10539.0] | 1.528x |
| 1x8 | 8 | 1 | 48 | 1 | reduce_root_mcast | 15955.0 [15930.0-15997.0] | reduce_scatter_push | 12033.0 [11940.0-12047.0] | 1.326x |
| 1x8 | 8 | 1 | 64 | 1 | reduce_root_mcast | 20987.0 [20958.0-21004.0] | reduce_scatter_mcast | 13492.0 [12810.0-15289.0] | 1.556x |
| 1x8 | 8 | 1 | 64 | 1 | reduce_root_mcast | 20987.0 [20958.0-21004.0] | reduce_scatter_push | 15584.0 [15539.0-15663.0] | 1.347x |
| 1x8 | 8 | 1 | 128 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 26904.0 [25756.0-27565.0] | - |
| 1x8 | 8 | 1 | 128 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_push | 29987.0 [29927.0-30040.0] | - |
| 1x11 | 11 | 1 | 8 | 1 | reduce_root_mcast | 4430.0 [4419.0-4447.0] | reduce_scatter_mcast | 3395.0 [3281.0-3547.0] | 1.305x |
| 1x11 | 11 | 1 | 8 | 1 | reduce_root_mcast | 4430.0 [4419.0-4447.0] | reduce_scatter_push | 3698.0 [3673.0-3724.0] | 1.198x |
| 1x11 | 11 | 1 | 16 | 1 | reduce_root_mcast | 7960.0 [7934.0-7974.0] | reduce_scatter_mcast | 9033.0 [7852.0-9441.0] | 0.881x |
| 1x11 | 11 | 1 | 16 | 1 | reduce_root_mcast | 7960.0 [7934.0-7974.0] | reduce_scatter_push | 6439.0 [6331.0-6452.0] | 1.236x |
| 1x11 | 11 | 1 | 24 | 1 | reduce_root_mcast | 11547.0 [11535.0-11604.0] | reduce_scatter_mcast | 9437.0 [8736.0-10316.0] | 1.224x |
| 1x11 | 11 | 1 | 24 | 1 | reduce_root_mcast | 11547.0 [11535.0-11604.0] | reduce_scatter_push | 8856.0 [8814.0-8893.0] | 1.304x |
| 1x11 | 11 | 1 | 32 | 1 | reduce_root_mcast | 15103.0 [15084.0-15188.0] | reduce_scatter_mcast | 10838.0 [10247.0-12032.0] | 1.394x |
| 1x11 | 11 | 1 | 32 | 1 | reduce_root_mcast | 15103.0 [15084.0-15188.0] | reduce_scatter_push | 11020.0 [11000.0-11050.0] | 1.371x |
| 1x11 | 11 | 1 | 48 | 1 | reduce_root_mcast | 22270.0 [22219.0-22333.0] | reduce_scatter_mcast | 16647.0 [16024.0-17860.0] | 1.338x |
| 1x11 | 11 | 1 | 48 | 1 | reduce_root_mcast | 22270.0 [22219.0-22333.0] | reduce_scatter_push | 15945.0 [15927.0-16035.0] | 1.397x |
| 1x11 | 11 | 1 | 64 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 28450.0 [25198.0-34359.0] | - |
| 1x11 | 11 | 1 | 64 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_push | 20643.0 [20620.0-20682.0] | - |
| 1x11 | 11 | 1 | 128 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 38396.0 [37378.0-39993.0] | - |
| 1x11 | 11 | 1 | 128 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_push | 39733.0 [39666.0-39827.0] | - |
| 10x1 | 10 | 1 | 8 | 1 | reduce_root_mcast | 3824.0 [3810.0-3853.0] | reduce_scatter_mcast | 3042.0 [2837.0-3638.0] | 1.257x |
| 10x1 | 10 | 1 | 8 | 1 | reduce_root_mcast | 3824.0 [3810.0-3853.0] | reduce_scatter_push | 3306.0 [3235.0-3334.0] | 1.157x |
| 10x1 | 10 | 1 | 16 | 1 | reduce_root_mcast | 6876.0 [6873.0-6904.0] | reduce_scatter_mcast | 8801.0 [8520.0-8969.0] | 0.781x |
| 10x1 | 10 | 1 | 16 | 1 | reduce_root_mcast | 6876.0 [6873.0-6904.0] | reduce_scatter_push | 5797.0 [5726.0-5847.0] | 1.186x |
| 10x1 | 10 | 1 | 24 | 1 | reduce_root_mcast | 9983.0 [9969.0-10047.0] | reduce_scatter_mcast | 9292.0 [8459.0-9732.0] | 1.074x |
| 10x1 | 10 | 1 | 24 | 1 | reduce_root_mcast | 9983.0 [9969.0-10047.0] | reduce_scatter_push | 7966.0 [7871.0-7992.0] | 1.253x |
| 10x1 | 10 | 1 | 32 | 1 | reduce_root_mcast | 13072.0 [13061.0-13096.0] | reduce_scatter_mcast | 10313.0 [9146.0-11253.0] | 1.268x |
| 10x1 | 10 | 1 | 32 | 1 | reduce_root_mcast | 13072.0 [13061.0-13096.0] | reduce_scatter_push | 10176.0 [10146.0-10237.0] | 1.285x |
| 10x1 | 10 | 1 | 48 | 1 | reduce_root_mcast | 19262.0 [19250.0-19313.0] | reduce_scatter_mcast | 15199.0 [13733.0-15647.0] | 1.267x |
| 10x1 | 10 | 1 | 48 | 1 | reduce_root_mcast | 19262.0 [19250.0-19313.0] | reduce_scatter_push | 14412.0 [14373.0-14439.0] | 1.337x |
| 10x1 | 10 | 1 | 64 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 20038.0 [19050.0-25513.0] | - |
| 10x1 | 10 | 1 | 64 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_push | 18831.0 [18793.0-18864.0] | - |
| 10x1 | 10 | 1 | 128 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 34650.0 [32543.0-37164.0] | - |
| 10x1 | 10 | 1 | 128 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_push | 36155.0 [36134.0-36187.0] | - |
| 2x8 | 16 | 1 | 8 | 1 | reduce_root_mcast | 5921.0 [5909.0-5939.0] | reduce_scatter_mcast | 3233.0 [3207.0-3271.0] | 1.831x |
| 2x8 | 16 | 1 | 8 | 1 | reduce_root_mcast | 5921.0 [5909.0-5939.0] | reduce_scatter_push | 3619.0 [3561.0-3640.0] | 1.636x |
| 2x8 | 16 | 1 | 16 | 1 | reduce_root_mcast | 10643.0 [10606.0-10761.0] | reduce_scatter_mcast | 4664.0 [4579.0-4861.0] | 2.282x |
| 2x8 | 16 | 1 | 16 | 1 | reduce_root_mcast | 10643.0 [10606.0-10761.0] | reduce_scatter_push | 5477.0 [5398.0-5540.0] | 1.943x |
| 2x8 | 16 | 1 | 24 | 1 | reduce_root_mcast | 15376.0 [15359.0-15564.0] | reduce_scatter_mcast | 9727.0 [9035.0-10253.0] | 1.581x |
| 2x8 | 16 | 1 | 24 | 1 | reduce_root_mcast | 15376.0 [15359.0-15564.0] | reduce_scatter_push | 7624.0 [7547.0-7671.0] | 2.017x |
| 2x8 | 16 | 1 | 32 | 1 | reduce_root_mcast | 20096.0 [20071.0-20355.0] | reduce_scatter_mcast | 13536.0 [11779.0-15473.0] | 1.485x |
| 2x8 | 16 | 1 | 32 | 1 | reduce_root_mcast | 20096.0 [20071.0-20355.0] | reduce_scatter_push | 9076.0 [9024.0-9166.0] | 2.214x |
| 2x8 | 16 | 1 | 48 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 20692.0 [20027.0-21322.0] | - |
| 2x8 | 16 | 1 | 48 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_push | 12737.0 [12651.0-12747.0] | - |
| 2x8 | 16 | 1 | 64 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 28383.0 [26947.0-28999.0] | - |
| 2x8 | 16 | 1 | 64 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_push | 16429.0 [16372.0-16576.0] | - |
| 2x8 | 16 | 1 | 128 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 52670.0 [51127.0-54210.0] | - |
| 2x8 | 16 | 1 | 128 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_push | 30972.0 [30879.0-31162.0] | - |
| 4x4 | 16 | 1 | 8 | 1 | reduce_root_mcast | 5970.0 [5966.0-6019.0] | reduce_scatter_mcast | 2693.0 [2668.0-2706.0] | 2.217x |
| 4x4 | 16 | 1 | 8 | 1 | reduce_root_mcast | 5970.0 [5966.0-6019.0] | reduce_scatter_push | 3020.0 [2963.0-3054.0] | 1.977x |
| 4x4 | 16 | 1 | 16 | 1 | reduce_root_mcast | 10724.0 [10711.0-10787.0] | reduce_scatter_mcast | 3401.0 [3384.0-3449.0] | 3.153x |
| 4x4 | 16 | 1 | 16 | 1 | reduce_root_mcast | 10724.0 [10711.0-10787.0] | reduce_scatter_push | 4322.0 [4269.0-4420.0] | 2.481x |
| 4x4 | 16 | 1 | 24 | 1 | reduce_root_mcast | 15492.0 [15470.0-15548.0] | reduce_scatter_mcast | 4569.0 [4523.0-4696.0] | 3.391x |
| 4x4 | 16 | 1 | 24 | 1 | reduce_root_mcast | 15492.0 [15470.0-15548.0] | reduce_scatter_push | 5924.0 [5821.0-6032.0] | 2.615x |
| 4x4 | 16 | 1 | 32 | 1 | reduce_root_mcast | 20266.0 [20239.0-20279.0] | reduce_scatter_mcast | 5577.0 [5554.0-6296.0] | 3.634x |
| 4x4 | 16 | 1 | 32 | 1 | reduce_root_mcast | 20266.0 [20239.0-20279.0] | reduce_scatter_push | 7098.0 [7018.0-7234.0] | 2.855x |
| 4x4 | 16 | 1 | 48 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 7642.0 [7584.0-7841.0] | - |
| 4x4 | 16 | 1 | 48 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_push | 9928.0 [9767.0-10153.0] | - |
| 4x4 | 16 | 1 | 64 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 9902.0 [9741.0-10152.0] | - |
| 4x4 | 16 | 1 | 64 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_push | 12776.0 [12556.0-13096.0] | - |
| 4x4 | 16 | 1 | 128 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 21496.0 [20533.0-24417.0] | - |
| 4x4 | 16 | 1 | 128 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_push | 24116.0 [23701.0-24476.0] | - |
| 2x11 | 22 | 1 | 8 | 1 | reduce_root_mcast | 7674.0 [7646.0-7761.0] | reduce_scatter_mcast | 4338.0 [4058.0-4422.0] | 1.769x |
| 2x11 | 22 | 1 | 8 | 1 | reduce_root_mcast | 7674.0 [7646.0-7761.0] | reduce_scatter_push | 4227.0 [4203.0-4344.0] | 1.815x |
| 2x11 | 22 | 1 | 16 | 1 | reduce_root_mcast | 14054.0 [14033.0-14218.0] | reduce_scatter_mcast | 7562.0 [7344.0-7694.0] | 1.859x |
| 2x11 | 22 | 1 | 16 | 1 | reduce_root_mcast | 14054.0 [14033.0-14218.0] | reduce_scatter_push | 6770.0 [6694.0-6815.0] | 2.076x |
| 2x11 | 22 | 1 | 24 | 1 | reduce_root_mcast | 20397.0 [20396.0-20420.0] | reduce_scatter_mcast | 17060.0 [16254.0-17390.0] | 1.196x |
| 2x11 | 22 | 1 | 24 | 1 | reduce_root_mcast | 20397.0 [20396.0-20420.0] | reduce_scatter_push | 9807.0 [9762.0-9871.0] | 2.080x |
| 2x11 | 22 | 1 | 32 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 17679.0 [17207.0-18228.0] | - |
| 2x11 | 22 | 1 | 32 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_push | 12027.0 [11995.0-12073.0] | - |
| 2x11 | 22 | 1 | 48 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 31808.0 [29639.0-32904.0] | - |
| 2x11 | 22 | 1 | 48 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_push | 16907.0 [16765.0-17062.0] | - |
| 2x11 | 22 | 1 | 64 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 43190.0 [41050.0-45727.0] | - |
| 2x11 | 22 | 1 | 64 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_push | 21233.0 [21128.0-21278.0] | - |
| 2x11 | 22 | 1 | 128 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 81953.0 [79328.0-83567.0] | - |
| 2x11 | 22 | 1 | 128 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_push | 40616.0 [40515.0-40815.0] | - |
| 5x5 | 25 | 1 | 8 | 1 | reduce_root_mcast | 8814.0 [8791.0-8827.0] | reduce_scatter_mcast | 3247.0 [3179.0-3281.0] | 2.715x |
| 5x5 | 25 | 1 | 8 | 1 | reduce_root_mcast | 8814.0 [8791.0-8827.0] | reduce_scatter_push | 3701.0 [3615.0-3760.0] | 2.382x |
| 5x5 | 25 | 1 | 16 | 1 | reduce_root_mcast | 16282.0 [16276.0-16389.0] | reduce_scatter_mcast | 4128.0 [4091.0-4181.0] | 3.944x |
| 5x5 | 25 | 1 | 16 | 1 | reduce_root_mcast | 16282.0 [16276.0-16389.0] | reduce_scatter_push | 4939.0 [4873.0-5088.0] | 3.297x |
| 5x5 | 25 | 1 | 24 | 1 | reduce_root_mcast | 23763.0 [23753.0-23916.0] | reduce_scatter_mcast | 5174.0 [5075.0-5251.0] | 4.593x |
| 5x5 | 25 | 1 | 24 | 1 | reduce_root_mcast | 23763.0 [23753.0-23916.0] | reduce_scatter_push | 6645.0 [6552.0-6765.0] | 3.576x |
| 5x5 | 25 | 1 | 32 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 7430.0 [6736.0-8866.0] | - |
| 5x5 | 25 | 1 | 32 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_push | 9074.0 [8833.0-9230.0] | - |
| 5x5 | 25 | 1 | 48 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 9576.0 [9504.0-10791.0] | - |
| 5x5 | 25 | 1 | 48 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_push | 11835.0 [11364.0-11873.0] | - |
| 5x5 | 25 | 1 | 64 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 13290.0 [12387.0-21480.0] | - |
| 5x5 | 25 | 1 | 64 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_push | 15693.0 [15214.0-15941.0] | - |
| 5x5 | 25 | 1 | 128 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_mcast | 29293.0 [28339.0-30828.0] | - |
| 5x5 | 25 | 1 | 128 | 1 | reduce_root_mcast | does not fit (L1) | reduce_scatter_push | 30120.0 [29464.0-30713.0] | - |

### L1 ceilings (same probe, 1 group, one correctness run per size)

Largest tiles per Tensix core whose circular buffers fit, bracketed by the first size that does not
(`Statically allocated circular buffers ... clash with L1 buffers`):

| Group | `reduce_root_mcast` | `tree_reduce_mcast` | `reduce_scatter_mcast` | `reduce_scatter_push` |
|---|---|---|---|---|
| `1x8` | 70 (72 fails) | = root on 1-D | 224 (232 fails) | 224 (232 fails) |
| `4x4` | 36 (40 fails) | 64 (72 fails) | 224 (232 fails) | not measured |

### Reading it

- **Flush before signal** saves a nearly constant ~50–200 ns per fenced signal (a write-acknowledgement round
  trip; longest on `2x11`). Pull has one per all-reduce, push two. Isolated groups at 1–6 tiles per Tensix core:
  pull 1.03–1.10×, push 1.06–1.24×; packed 1-D shapes: pull 1.02–1.09×, push 1.06–1.18×; the packed `2x11`
  cells are noisy (pull 0.96–1.27×, push 0.94–1.19×). At 32 tiles it is a null (0.96–1.06×; one noisy packed
  `2x11` push cell 1.12×). Group size (4–22 members) does not change it.
- **Root reduction is linear and steady** at about 40 ns per member-tile (members × tiles per Tensix core),
  with under 1 % spread on an isolated group, until `(G + 2) · T` tiles of L1 run out (`1x8` fits at 70 tiles = 1 400 KiB and fails
  at 72 = 1 440 KiB).
- **Pull reduce-scatter on 1-D lines** fades with payload at kernel-iters 10: `1x8` reaches parity at 32–48
  tiles per Tensix core when packed (0.93–0.98×); lines of 10–11 Tensix cores lose from 16 tiles packed
  (0.76–0.93×) and from 16 (`10x1`) or 24 (`1x11`) isolated. At kernel-iters 1 pull on lines is erratic
  (0.78–1.56× vs root, trial spread 5–32 %). **Push on the same lines** keeps 1.11–1.40× over root with at
  most 3 % spread. **2-D groups** keep 1.59–4.93× (isolated) / 1.11–1.86× (packed) at every payload root
  reduction fits.
- **2-D reducers:** reduce-scatter wins an isolated 16-core group at 6 tiles (1.92–2.05× vs root), tree reduce
  wins at 1 tile (1.07–1.22×) and on the packed grid (1.36–1.43×), where reduce-scatter turns noisy (up to 12 %).
- The measured nulls stay nulls: rings and all-gathers are 1.7–13.5× slower than the best reducer in every
  placement of the `--variant all` sweep.

## Regime check (Wormhole B0 n150)

`test_tensix_all_reduce_regimes`, baseline `reduce_root_mcast` vs lever `reduce_scatter_mcast`, bf16,
kernel-iters=10, interleaved A/B, median of 11 retained trials (min-max in brackets), ns per all-reduce.
Three runs per case:

| Group | Groups | Tiles/core | Run | root ns | reduce-scatter ns | root / RS |
|---|---:|---:|---:|---|---|---:|
| 1x8 | 8 | 6 | 1 | 6145.3 [6136.4-6153.5] | 3663.2 [3601.2-3707.6] | 1.678x |
| 1x8 | 8 | 6 | 2 | 6146.6 [6132.6-6150.1] | 3645.1 [3599.7-3690.1] | 1.686x |
| 1x8 | 8 | 6 | 3 | 6142.2 [6137.6-6150.4] | 3646.1 [3609.9-3690.6] | 1.685x |
| 1x4 | 16 | 6 | 1 | 3976.0 [3957.4-4129.7] | 4663.5 [4348.5-5426.5] | 0.853x |
| 1x4 | 16 | 6 | 2 | 3972.4 [3958.9-4254.0] | 5120.5 [4558.7-5556.2] | 0.776x |
| 1x4 | 16 | 6 | 3 | 3980.1 [3949.8-4032.7] | 5004.6 [4556.1-5491.7] | 0.795x |
| 1x8 | 8 | 1 | 1 | 1613.2 [1603.9-1618.6] | 1994.0 [1990.2-1998.4] | 0.809x |
| 1x8 | 8 | 1 | 2 | 1614.0 [1603.0-1621.5] | 1993.0 [1990.1-1999.0] | 0.810x |
| 1x8 | 8 | 1 | 3 | 1613.8 [1606.1-1623.5] | 1995.3 [1989.0-2000.0] | 0.809x |

The per-row-vector payload (`row_sum_all_reduce`) measurements are in its own example's report,
[`../tensix_all_reduce_row_vector/report.md`](../tensix_all_reduce_row_vector/report.md).
