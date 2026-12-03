# Per-row-vector all-reduce report

## Blackhole p150b 11x10 = 110 Tensix cores — per-row-vector payload (`row_sum_all_reduce`), bh-50-special-adamjanovic-for-reservation-188663

fw 19.7.0, AICLK 1350 MHz. A row WIDTH_SHARDED over K Tensix cores (members) at logical (0, 0) of the 11x10
worker grid, b tile-rows and w = 1 bf16 tile per member per tile-row. Each member row-reduces its slice into a
float32 partial (column 0 of one 4096 B tile per tile-row); one owner per tile-row adds the K partials; every
member ends with the whole-row sums as column 0 of a float32 tile. Every variant is correctness-gated (exact vs
torch, column 0 of every member's output) before it is timed. `DEVICE KERNEL DURATION [ns]` per launch,
median of 5 interleaved trials. Bytes per member per tile-row on the wire: tile partial 4096 B, faces 0/2
2048 B, row 128 B; return 4096 B (`_faces_return`: 2048 B). Placements follow the 11-wide grid (K = 12 is
2x6, K = 110 is the whole 10x11 grid).

### K = 2–64, b = 1 and 4 (`test_tensix_all_reduce_row_vector_sweep`, `AR_RV_SWEEP=1`; K = 128 does not fit 110 Tensix cores)

box=bh-50-special-adamjanovic-for-reservation-188663  arch=Arch.BLACKHOLE  clock=1350.0 MHz (profiler log header)  N=5 (median, interleaved)  kernel-iters=1 (per-launch latency)

#### Every variant

| K (members) | Placement | b (tile-rows / member) | w (tiles / member / tile-row) | Method | ns | vs tile_partial_unicast |
|---:|---|---:|---:|---|---:|---:|
| 2 | 1x2 | 1 | 1 | tile_partial_unicast | 1777 | 1.00x |
| 2 | 1x2 | 1 | 1 | faces_partial_unicast | 1859 | 0.96x |
| 2 | 1x2 | 1 | 1 | row_partial_unicast | 2114 | 0.84x |
| 2 | 1x2 | 1 | 1 | tile_partial_mcast | 2103 | 0.84x |
| 2 | 1x2 | 1 | 1 | faces_partial_mcast | 2054 | 0.87x |
| 2 | 1x2 | 1 | 1 | row_partial_mcast | 2338 | 0.76x |
| 2 | 1x2 | 1 | 1 | faces_partial_faces_return_unicast | 1742 | 1.02x |
| 2 | 1x2 | 1 | 1 | faces_partial_faces_return_mcast | 2201 | 0.81x |
| 4 | 1x4 | 1 | 1 | tile_partial_unicast | 2054 | 1.00x |
| 4 | 1x4 | 1 | 1 | faces_partial_unicast | 2030 | 1.01x |
| 4 | 1x4 | 1 | 1 | row_partial_unicast | 2238 | 0.92x |
| 4 | 1x4 | 1 | 1 | tile_partial_mcast | 2193 | 0.94x |
| 4 | 1x4 | 1 | 1 | faces_partial_mcast | 2140 | 0.96x |
| 4 | 1x4 | 1 | 1 | row_partial_mcast | 2360 | 0.87x |
| 4 | 1x4 | 1 | 1 | faces_partial_faces_return_unicast | 1999 | 1.03x |
| 4 | 1x4 | 1 | 1 | faces_partial_faces_return_mcast | 2293 | 0.90x |
| 8 | 1x8 | 1 | 1 | tile_partial_unicast | 2638 | 1.00x |
| 8 | 1x8 | 1 | 1 | faces_partial_unicast | 2468 | 1.07x |
| 8 | 1x8 | 1 | 1 | row_partial_unicast | 2587 | 1.02x |
| 8 | 1x8 | 1 | 1 | tile_partial_mcast | 2463 | 1.07x |
| 8 | 1x8 | 1 | 1 | faces_partial_mcast | 2315 | 1.14x |
| 8 | 1x8 | 1 | 1 | row_partial_mcast | 2417 | 1.09x |
| 8 | 1x8 | 1 | 1 | faces_partial_faces_return_unicast | 2510 | 1.05x |
| 8 | 1x8 | 1 | 1 | faces_partial_faces_return_mcast | 2441 | 1.08x |
| 12 | 2x6 | 1 | 1 | tile_partial_unicast | 3450 | 1.00x |
| 12 | 2x6 | 1 | 1 | faces_partial_unicast | 3190 | 1.08x |
| 12 | 2x6 | 1 | 1 | row_partial_unicast | 3185 | 1.08x |
| 12 | 2x6 | 1 | 1 | tile_partial_mcast | 3140 | 1.10x |
| 12 | 2x6 | 1 | 1 | faces_partial_mcast | 2934 | 1.18x |
| 12 | 2x6 | 1 | 1 | row_partial_mcast | 2907 | 1.19x |
| 12 | 2x6 | 1 | 1 | faces_partial_faces_return_unicast | 3271 | 1.05x |
| 12 | 2x6 | 1 | 1 | faces_partial_faces_return_mcast | 3190 | 1.08x |
| 16 | 2x8 | 1 | 1 | tile_partial_unicast | 3948 | 1.00x |
| 16 | 2x8 | 1 | 1 | faces_partial_unicast | 3656 | 1.08x |
| 16 | 2x8 | 1 | 1 | row_partial_unicast | 3536 | 1.12x |
| 16 | 2x8 | 1 | 1 | tile_partial_mcast | 3366 | 1.17x |
| 16 | 2x8 | 1 | 1 | faces_partial_mcast | 3096 | 1.28x |
| 16 | 2x8 | 1 | 1 | row_partial_mcast | 2933 | 1.35x |
| 16 | 2x8 | 1 | 1 | faces_partial_faces_return_unicast | 3739 | 1.06x |
| 16 | 2x8 | 1 | 1 | faces_partial_faces_return_mcast | 3296 | 1.20x |
| 32 | 4x8 | 1 | 1 | tile_partial_unicast | 6330 | 1.00x |
| 32 | 4x8 | 1 | 1 | faces_partial_unicast | 5550 | 1.14x |
| 32 | 4x8 | 1 | 1 | row_partial_unicast | 4918 | 1.29x |
| 32 | 4x8 | 1 | 1 | tile_partial_mcast | 4516 | 1.40x |
| 32 | 4x8 | 1 | 1 | faces_partial_mcast | 3737 | 1.69x |
| 32 | 4x8 | 1 | 1 | row_partial_mcast | 3067 | 2.06x |
| 32 | 4x8 | 1 | 1 | faces_partial_faces_return_unicast | 5676 | 1.12x |
| 32 | 4x8 | 1 | 1 | faces_partial_faces_return_mcast | 3934 | 1.61x |
| 64 | 8x8 | 1 | 1 | tile_partial_unicast | 10963 | 1.00x |
| 64 | 8x8 | 1 | 1 | faces_partial_unicast | 9421 | 1.16x |
| 64 | 8x8 | 1 | 1 | row_partial_unicast | 7823 | 1.40x |
| 64 | 8x8 | 1 | 1 | tile_partial_mcast | 6644 | 1.65x |
| 64 | 8x8 | 1 | 1 | faces_partial_mcast | 5116 | 2.14x |
| 64 | 8x8 | 1 | 1 | row_partial_mcast | 3464 | 3.16x |
| 64 | 8x8 | 1 | 1 | faces_partial_faces_return_unicast | 9686 | 1.13x |
| 64 | 8x8 | 1 | 1 | faces_partial_faces_return_mcast | 5307 | 2.07x |
| 4 | 1x4 | 4 | 1 | tile_partial_unicast | 2784 | 1.00x |
| 4 | 1x4 | 4 | 1 | faces_partial_unicast | 2581 | 1.08x |
| 4 | 1x4 | 4 | 1 | row_partial_unicast | 3047 | 0.91x |
| 4 | 1x4 | 4 | 1 | tile_partial_mcast | 3049 | 0.91x |
| 4 | 1x4 | 4 | 1 | faces_partial_mcast | 2863 | 0.97x |
| 4 | 1x4 | 4 | 1 | row_partial_mcast | 3237 | 0.86x |
| 4 | 1x4 | 4 | 1 | faces_partial_faces_return_unicast | 2379 | 1.17x |
| 4 | 1x4 | 4 | 1 | faces_partial_faces_return_mcast | 3994 | 0.70x |
| 8 | 1x8 | 4 | 1 | tile_partial_unicast | 4500 | 1.00x |
| 8 | 1x8 | 4 | 1 | faces_partial_unicast | 3776 | 1.19x |
| 8 | 1x8 | 4 | 1 | row_partial_unicast | 3690 | 1.22x |
| 8 | 1x8 | 4 | 1 | tile_partial_mcast | 3977 | 1.13x |
| 8 | 1x8 | 4 | 1 | faces_partial_mcast | 3361 | 1.34x |
| 8 | 1x8 | 4 | 1 | row_partial_mcast | 3276 | 1.37x |
| 8 | 1x8 | 4 | 1 | faces_partial_faces_return_unicast | 3337 | 1.35x |
| 8 | 1x8 | 4 | 1 | faces_partial_faces_return_mcast | 4560 | 0.99x |
| 12 | 2x6 | 4 | 1 | tile_partial_unicast | 5028 | 1.00x |
| 12 | 2x6 | 4 | 1 | faces_partial_unicast | 4447 | 1.13x |
| 12 | 2x6 | 4 | 1 | row_partial_unicast | 4247 | 1.18x |
| 12 | 2x6 | 4 | 1 | tile_partial_mcast | 4461 | 1.13x |
| 12 | 2x6 | 4 | 1 | faces_partial_mcast | 3913 | 1.28x |
| 12 | 2x6 | 4 | 1 | row_partial_mcast | 3826 | 1.31x |
| 12 | 2x6 | 4 | 1 | faces_partial_faces_return_unicast | 3908 | 1.29x |
| 12 | 2x6 | 4 | 1 | faces_partial_faces_return_mcast | 5940 | 0.85x |
| 16 | 2x8 | 4 | 1 | tile_partial_unicast | 6106 | 1.00x |
| 16 | 2x8 | 4 | 1 | faces_partial_unicast | 5261 | 1.16x |
| 16 | 2x8 | 4 | 1 | row_partial_unicast | 4815 | 1.27x |
| 16 | 2x8 | 4 | 1 | tile_partial_mcast | 4969 | 1.23x |
| 16 | 2x8 | 4 | 1 | faces_partial_mcast | 4136 | 1.48x |
| 16 | 2x8 | 4 | 1 | row_partial_mcast | 3897 | 1.57x |
| 16 | 2x8 | 4 | 1 | faces_partial_faces_return_unicast | 4561 | 1.34x |
| 16 | 2x8 | 4 | 1 | faces_partial_faces_return_mcast | 6261 | 0.98x |
| 32 | 4x8 | 4 | 1 | tile_partial_unicast | 9452 | 1.00x |
| 32 | 4x8 | 4 | 1 | faces_partial_unicast | 8062 | 1.17x |
| 32 | 4x8 | 4 | 1 | row_partial_unicast | 7052 | 1.34x |
| 32 | 4x8 | 4 | 1 | tile_partial_mcast | 6295 | 1.50x |
| 32 | 4x8 | 4 | 1 | faces_partial_mcast | 4959 | 1.91x |
| 32 | 4x8 | 4 | 1 | row_partial_mcast | 4012 | 2.36x |
| 32 | 4x8 | 4 | 1 | faces_partial_faces_return_unicast | 6785 | 1.39x |
| 32 | 4x8 | 4 | 1 | faces_partial_faces_return_mcast | 7078 | 1.34x |
| 64 | 8x8 | 4 | 1 | tile_partial_unicast | 14953 | 1.00x |
| 64 | 8x8 | 4 | 1 | faces_partial_unicast | 12875 | 1.16x |
| 64 | 8x8 | 4 | 1 | row_partial_unicast | 10456 | 1.43x |
| 64 | 8x8 | 4 | 1 | tile_partial_mcast | 8584 | 1.74x |
| 64 | 8x8 | 4 | 1 | faces_partial_mcast | 6513 | 2.30x |
| 64 | 8x8 | 4 | 1 | row_partial_mcast | 4443 | 3.37x |
| 64 | 8x8 | 4 | 1 | faces_partial_faces_return_unicast | 10924 | 1.37x |
| 64 | 8x8 | 4 | 1 | faces_partial_faces_return_mcast | 8566 | 1.75x |

#### Lever speedups (baseline ns / lever ns; < 1.00x = the lever is slower)

| K | b | w | tile -> faces, unicast | tile -> faces, mcast | faces -> row, unicast | faces -> row, mcast | unicast -> mcast, tile | unicast -> mcast, faces | unicast -> mcast, row | faces return, unicast | faces return, mcast | both: tile+unicast -> row+mcast | fastest |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2 | 1 | 1 | 0.96x | 1.02x | 0.88x | 0.88x | 0.84x | 0.91x | 0.90x | 1.07x | 0.93x | 0.76x | `faces_partial_faces_return_unicast` 1742 ns |
| 4 | 1 | 1 | 1.01x | 1.02x | 0.91x | 0.91x | 0.94x | 0.95x | 0.95x | 1.02x | 0.93x | 0.87x | `faces_partial_faces_return_unicast` 1999 ns |
| 8 | 1 | 1 | 1.07x | 1.06x | 0.95x | 0.96x | 1.07x | 1.07x | 1.07x | 0.98x | 0.95x | 1.09x | `faces_partial_mcast` 2315 ns |
| 12 | 1 | 1 | 1.08x | 1.07x | 1.00x | 1.01x | 1.10x | 1.09x | 1.10x | 0.98x | 0.92x | 1.19x | `row_partial_mcast` 2907 ns |
| 16 | 1 | 1 | 1.08x | 1.09x | 1.03x | 1.06x | 1.17x | 1.18x | 1.21x | 0.98x | 0.94x | 1.35x | `row_partial_mcast` 2933 ns |
| 32 | 1 | 1 | 1.14x | 1.21x | 1.13x | 1.22x | 1.40x | 1.49x | 1.60x | 0.98x | 0.95x | 2.06x | `row_partial_mcast` 3067 ns |
| 64 | 1 | 1 | 1.16x | 1.30x | 1.20x | 1.48x | 1.65x | 1.84x | 2.26x | 0.97x | 0.96x | 3.16x | `row_partial_mcast` 3464 ns |
| 4 | 4 | 1 | 1.08x | 1.06x | 0.85x | 0.88x | 0.91x | 0.90x | 0.94x | 1.08x | 0.72x | 0.86x | `faces_partial_faces_return_unicast` 2379 ns |
| 8 | 4 | 1 | 1.19x | 1.18x | 1.02x | 1.03x | 1.13x | 1.12x | 1.13x | 1.13x | 0.74x | 1.37x | `row_partial_mcast` 3276 ns |
| 12 | 4 | 1 | 1.13x | 1.14x | 1.05x | 1.02x | 1.13x | 1.14x | 1.11x | 1.14x | 0.66x | 1.31x | `row_partial_mcast` 3826 ns |
| 16 | 4 | 1 | 1.16x | 1.20x | 1.09x | 1.06x | 1.23x | 1.27x | 1.24x | 1.15x | 0.66x | 1.57x | `row_partial_mcast` 3897 ns |
| 32 | 4 | 1 | 1.17x | 1.27x | 1.14x | 1.24x | 1.50x | 1.63x | 1.76x | 1.19x | 0.70x | 2.36x | `row_partial_mcast` 4012 ns |
| 64 | 4 | 1 | 1.16x | 1.32x | 1.23x | 1.47x | 1.74x | 1.98x | 2.35x | 1.18x | 0.76x | 3.37x | `row_partial_mcast` 4443 ns |

### K = 96 and 110 (`AR_RV_SWEEP=1 AR_RV_MEMBERS=96,110`)

box=bh-50-special-adamjanovic-for-reservation-188663  arch=Arch.BLACKHOLE  clock=1350.0 MHz (profiler log header)  N=5 (median, interleaved)  kernel-iters=1 (per-launch latency)

#### Every variant

| K (members) | Placement | b (tile-rows / member) | w (tiles / member / tile-row) | Method | ns | vs tile_partial_unicast |
|---:|---|---:|---:|---|---:|---:|
| 96 | 9x11 (last row 8) | 1 | 1 | tile_partial_unicast | 15553 | 1.00x |
| 96 | 9x11 (last row 8) | 1 | 1 | faces_partial_unicast | 13199 | 1.18x |
| 96 | 9x11 (last row 8) | 1 | 1 | row_partial_unicast | 10633 | 1.46x |
| 96 | 9x11 (last row 8) | 1 | 1 | tile_partial_mcast | 8750 | 1.78x |
| 96 | 9x11 (last row 8) | 1 | 1 | faces_partial_mcast | 6384 | 2.44x |
| 96 | 9x11 (last row 8) | 1 | 1 | row_partial_mcast | 3819 | 4.07x |
| 96 | 9x11 (last row 8) | 1 | 1 | faces_partial_faces_return_unicast | 13647 | 1.14x |
| 96 | 9x11 (last row 8) | 1 | 1 | faces_partial_faces_return_mcast | 6643 | 2.34x |
| 110 | 10x11 | 1 | 1 | tile_partial_unicast | 17679 | 1.00x |
| 110 | 10x11 | 1 | 1 | faces_partial_unicast | 14972 | 1.18x |
| 110 | 10x11 | 1 | 1 | row_partial_unicast | 12069 | 1.46x |
| 110 | 10x11 | 1 | 1 | tile_partial_mcast | 9783 | 1.81x |
| 110 | 10x11 | 1 | 1 | faces_partial_mcast | 7077 | 2.50x |
| 110 | 10x11 | 1 | 1 | row_partial_mcast | 4116 | 4.30x |
| 110 | 10x11 | 1 | 1 | faces_partial_faces_return_unicast | 15488 | 1.14x |
| 110 | 10x11 | 1 | 1 | faces_partial_faces_return_mcast | 7375 | 2.40x |
| 96 | 9x11 (last row 8) | 4 | 1 | tile_partial_unicast | 20736 | 1.00x |
| 96 | 9x11 (last row 8) | 4 | 1 | faces_partial_unicast | 17781 | 1.17x |
| 96 | 9x11 (last row 8) | 4 | 1 | row_partial_unicast | 14204 | 1.46x |
| 96 | 9x11 (last row 8) | 4 | 1 | tile_partial_mcast | 10839 | 1.91x |
| 96 | 9x11 (last row 8) | 4 | 1 | faces_partial_mcast | 7767 | 2.67x |
| 96 | 9x11 (last row 8) | 4 | 1 | row_partial_mcast | 4821 | 4.30x |
| 96 | 9x11 (last row 8) | 4 | 1 | faces_partial_faces_return_unicast | 15035 | 1.38x |
| 96 | 9x11 (last row 8) | 4 | 1 | faces_partial_faces_return_mcast | 9884 | 2.10x |
| 110 | 10x11 | 4 | 1 | tile_partial_unicast | 23390 | 1.00x |
| 110 | 10x11 | 4 | 1 | faces_partial_unicast | 19813 | 1.18x |
| 110 | 10x11 | 4 | 1 | row_partial_unicast | 15593 | 1.50x |
| 110 | 10x11 | 4 | 1 | tile_partial_mcast | 12057 | 1.94x |
| 110 | 10x11 | 4 | 1 | faces_partial_mcast | 8571 | 2.73x |
| 110 | 10x11 | 4 | 1 | row_partial_mcast | 5167 | 4.53x |
| 110 | 10x11 | 4 | 1 | faces_partial_faces_return_unicast | 17002 | 1.38x |
| 110 | 10x11 | 4 | 1 | faces_partial_faces_return_mcast | 10726 | 2.18x |

#### Lever speedups (baseline ns / lever ns; < 1.00x = the lever is slower)

| K | b | w | tile -> faces, unicast | tile -> faces, mcast | faces -> row, unicast | faces -> row, mcast | unicast -> mcast, tile | unicast -> mcast, faces | unicast -> mcast, row | faces return, unicast | faces return, mcast | both: tile+unicast -> row+mcast | fastest |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 96 | 1 | 1 | 1.18x | 1.37x | 1.24x | 1.67x | 1.78x | 2.07x | 2.78x | 0.97x | 0.96x | 4.07x | `row_partial_mcast` 3819 ns |
| 110 | 1 | 1 | 1.18x | 1.38x | 1.24x | 1.72x | 1.81x | 2.12x | 2.93x | 0.97x | 0.96x | 4.30x | `row_partial_mcast` 4116 ns |
| 96 | 4 | 1 | 1.17x | 1.40x | 1.25x | 1.61x | 1.91x | 2.29x | 2.95x | 1.18x | 0.79x | 4.30x | `row_partial_mcast` 4821 ns |
| 110 | 4 | 1 | 1.18x | 1.41x | 1.27x | 1.66x | 1.94x | 2.31x | 3.02x | 1.17x | 0.80x | 4.53x | `row_partial_mcast` 5167 ns |

### Regimes (`test_tensix_all_reduce_row_vector_regimes`, median of 11 interleaved trials, 3 passes)

ns = median over the 3 passes; speedup = min–max of the 3 passes. The two K = 110 regimes use the whole 11x10
grid. The K = 12, b = 4 regime pooled a confirmation pass in every run (22 trials per variant).

| Regime | Baseline -> lever | ns | Speedup | Kind on BH |
|---|---|---|---:|---|
| faces over tile, K=110 b=4 | `tile_partial_mcast` -> `faces_partial_mcast` | 12 097 -> 8 639 | 1.39–1.41x | helps |
| faces over tile, K=8 b=4 | `tile_partial_unicast` -> `faces_partial_unicast` | 4 484 -> 3 799 | 1.17–1.19x | helps |
| faces over tile, K=2 b=1 | `tile_partial_unicast` -> `faces_partial_unicast` | 1 793 -> 1 782 | 0.99–1.01x | does not help |
| row over faces, K=64 b=1 | `faces_partial_mcast` -> `row_partial_mcast` | 5 069 -> 3 463 | 1.46–1.47x | helps |
| row over faces, K=12 b=4 | `faces_partial_mcast` -> `row_partial_mcast` | 3 901 -> 3 796 | 1.03x | measure (BH null; helps on WH) |
| row over faces, K=4 b=1 | `faces_partial_unicast` -> `row_partial_unicast` | 1 993 -> 2 251 | 0.89x | does not help |
| row over faces, K=8 b=1 | `faces_partial_mcast` -> `row_partial_mcast` | 2 315 -> 2 410 | 0.96x | measure |
| row over faces, K=12 b=1 | `faces_partial_mcast` -> `row_partial_mcast` | 2 899 -> 2 873 | 1.00–1.01x | measure |
| mcast return, K=64 b=1 | `tile_partial_unicast` -> `tile_partial_mcast` | 10 978 -> 6 661 | 1.64–1.65x | helps |
| mcast return, K=16 b=4 | `faces_partial_unicast` -> `faces_partial_mcast` | 5 301 -> 4 166 | 1.26–1.27x | helps |
| mcast return, K=4 b=1 | `tile_partial_unicast` -> `tile_partial_mcast` | 2 068 -> 2 250 | 0.91–0.92x | does not help |
| mcast return, K=4 b=4 | `faces_partial_unicast` -> `faces_partial_mcast` | 2 628 -> 2 902 | 0.89–0.91x | does not help |
| faces return, unicast, K=16 b=4 | `faces_partial_unicast` -> `faces_partial_faces_return_unicast` | 5 193 -> 4 556 | 1.13–1.15x | helps |
| faces return, mcast, K=16 b=4 | `faces_partial_mcast` -> `faces_partial_faces_return_mcast` | 4 152 -> 6 256 | 0.66–0.67x | does not help |
| faces return, unicast, K=64 b=1 | `faces_partial_unicast` -> `faces_partial_faces_return_unicast` | 9 396 -> 9 714 | 0.97x | measure |
| both levers, K=110 b=4 | `tile_partial_unicast` -> `row_partial_mcast` | 23 308 -> 5 154 | 4.48–4.54x | helps |
| both levers, K=4 b=1 | `tile_partial_unicast` -> `row_partial_mcast` | 2 067 -> 2 392 | 0.86–0.87x | does not help |

### Reading it

- **Whole tile never wins meaningfully.** Faces 0/2 is 1.01–1.19x over the whole tile with unicast return from
  K = 4 (K = 2, b = 1: 0.96x in the sweep, 0.99–1.01x in the regime — a null) and up to 1.41x with multicast
  return (K = 110, b = 4).
- **Row partial (128 B) vs faces (2048 B):** loses at K <= 8 with b = 1 (0.88–0.96x: two transposes on every
  member plus the owner's transpose back and gather-row zero-fill) and at K = 4, b = 4 (0.85–0.88x); break-even
  at K = 12–16, b = 1 (1.00–1.06x) and at K = 8–16, b = 4 (1.02–1.09x; the K = 12, b = 4 regime: 1.03x); wins
  at K >= 32 at any b (1.13–1.72x).
- **Multicast return vs per-owner unicast:** loses at K <= 4 (0.84–0.95x), marginal at K = 8–12 (1.07–1.14x),
  wins from K = 16 (1.17–3.02x, growing with K: the unicast owner issues K writes of 4096 B, the multicast root
  issues one).
- **Faces 0/2 on the return:** helps only on a unicast return with b = 4 (1.08–1.19x); null at b = 1
  (0.97–1.02x from K = 4); always loses under multicast (0.92–0.96x at b = 1, 0.66–0.80x at b = 4: 2b small
  multicasts instead of one b x 4096 B multicast).
- **Best per regime:** K <= 4: `faces_partial_faces_return_unicast`; K = 8: faces + multicast at b = 1 (1.14x);
  at b = 4 row + multicast, faces + multicast and faces + faces-return unicast are within 3% of each other;
  K = 12–16: row + multicast, faces + multicast within 1–6%; K >= 32: `row_partial_mcast`. K = 110, b = 4:
  23 390 -> 5 167 ns = 4.53x.
