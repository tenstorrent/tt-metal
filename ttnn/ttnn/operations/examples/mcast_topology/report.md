# mcast_topology — measured reports

Delivery only (no compute). One block per box/arch.

## Wormhole B0 n150 — regime measurements

`test_mcast_topology_regimes`; 8x8 compute grid; bf16; delivery only; median of 10 interleaved windows x 5 launches (ranges min-max):

```
Mt Nt Kt   split  cores  per_core_dram ns         mcast_1d_pair ns        speedup
 8 32  4   8x8    64     16340 (16055-16406)      8643 (8560-8693)        1.89x
 8  8  4   8x8    64      9189                    6849                    1.34x
 4  4  4   4x4    16      4098 (3980-4324)        4051 (4003-4152)        1.01x
 2  2  4   2x2     4      2230 (2123-2349)        3117 (3090-3163)        0.72x
 2  8  4   2x8    16      3216                    3721                    0.86x
 8  2  4   8x2    16      5135                    5180                    0.99x
 1  8  4   1x8     8      2496                    2966                    0.84x
 8  1  4   8x1     8      4716                    4854                    0.97x
16 64  4   8x8    64     29928                   12640                    2.37x
16 64  1   8x8    64     10349                    6213                    1.67x
 8 32  1   8x8    64      7232                    5446                    1.33x
 8 32 16   8x8    64     56780                   21236                    2.67x
 8 32 64   8x8    64    261544                   75342                    3.47x
 4  4  1   4x4    16      2673                    2909                    0.92x
 4  4 32   4x4    16     19640                   16021                    1.23x
16 16  8   8x8    64     24082                   13907                    1.73x
24 24  4   8x8    64     21680                   11888                    1.82x
56 56  2   8x8    64     21263                   13111                    1.62x
64 64 16   8x8    64    208738                   81644                    2.56x
```

Test runs (8x8 / 4x4 / 2x2 speedup): 1.87x / 1.04x / 0.70x; 1.87x / 1.04x / 0.73x; 1.89x / 1.03x / 0.75x. The 4x4 assertion is `<= 1.08`.

## Blackhole p150b 11x10 = 110 Tensix cores — bh-50-special-adamjanovic-for-reservation-188663

| stamp | value |
|---|---|
| arch / board | Blackhole p150b, compute grid 11×10 = 110 Tensix cores, fw 19.7.0, AICLK 1350 MHz |
| metric / method | DEVICE KERNEL DURATION [ns], delivery only (no compute), bf16; `test_mcast_topology_device_perf` (median of 5-launch windows) and `test_mcast_topology_regimes` (median of 10 interleaved windows × 5 launches, 3 passes) |

### Sweep (`test_mcast_topology_device_perf`, default shape)

```
mcast_topology  box=bh-50-special-adamjanovic-for-reservation-188663  arch=Arch.BLACKHOLE  grid=11x10 (110 cores)  M=8t N=32t K=4t  delivery only (no compute)   N=5 (median of 5-launch windows)
  per_core_dram  split=8x8  cores= 64/110 ( 58%)  per-core DRAM reads                    8487 ns ±0.2%  -> 1.00x
  mcast_1d_pair  split=8x8  cores= 64/110 ( 58%)  2x Mcast (RowMajor + ColumnMajor)       4397 ns ±0.9%  -> 1.93x
```

### Boundary sweep / regimes

```
Mt Nt Kt   split  cores  per_core_dram ns   mcast_1d_pair ns   speedup       source
 8 32  4   8x8    64      8479               4412              1.91-1.93x    regime helps_8x8_64cores, 3 passes (ns: median of passes)
 4  4  4   4x4    16      1792               2259              0.79-0.80x    regime does_not_help_4x4_16cores, 3 passes
 2  2  4   2x2     4      1264               1934              0.65-0.66x    regime does_not_help_2x2_4cores, 3 passes
 8 32 16   8x8    64     30293               9490              3.19x         device_perf, MCT_TRIALS=10
 8 32 64   8x8    64    119767              31234              3.83x         device_perf, MCT_TRIALS=10
10 44  4   10x11 110     13034               5452              2.39x         device_perf, MCT_TRIALS=10
10 44 16   10x11 110     44914              11331              3.96x         device_perf, MCT_TRIALS=10
 5 22  4   5x11   55      4540               3482              1.30x         device_perf, MCT_TRIALS=10
 1 32  4   1x8     8      1804               2448              0.74x         device_perf, MCT_TRIALS=10
 2 32  4   2x8    16      2673               3050              0.88x         device_perf, MCT_TRIALS=10
```

Per-pass regime lines (baseline / lever median [min-max over 10 windows], speedup):

```
helps_8x8_64cores          8447.1 [8401.0-8589.2] / 4412.1 [4327.8-4457.8]  1.915x
                           8479.1 [8383.4-8628.2] / 4396.9 [4330.4-4427.4]  1.928x
                           8514.2 [8419.0-8576.8] / 4412.6 [4368.0-4440.6]  1.930x
does_not_help_4x4_16cores  1794.3 [1765.8-1827.0] / 2267.0 [2237.8-2297.2]  0.791x
                           1790.0 [1777.2-1814.6] / 2252.3 [2232.4-2300.0]  0.795x
                           1791.9 [1770.4-1824.2] / 2259.4 [2219.4-2299.0]  0.793x
does_not_help_2x2_4cores   1269.4 [1255.8-1277.6] / 1926.9 [1904.0-1956.4]  0.659x
                           1258.6 [1247.8-1277.4] / 1933.5 [1895.2-1967.8]  0.651x
                           1263.5 [1245.6-1281.2] / 1933.5 [1901.2-1971.6]  0.653x
```

### Reading it

- 4×4 (16 Tensix cores) **loses** on BH p150b (0.79-0.80x) where WH B0 n150 was flat (1.01-1.04x): the
  per-core DRAM baseline is 2.3x faster than on WH B0 (1792 vs 4186 ns) but the multicast path only 1.8x
  (2259 vs 4056 ns), so the two per-line semaphore handshakes are no longer paid for.
- Every 8x8 point gains more than on WH B0 (Kt 4 / 16 / 64: 1.91-1.93x / 3.19x / 3.83x vs 1.87x / 2.67x / 3.47x),
  and the full-grid 10x11 split (lines of 10 and 11 Tensix cores) reaches 2.39x at Kt 4 and 3.96x at Kt 16.
- The boundary sits between 4x4 (0.79x) and 5x11 (1.30x); 1x8 and 2x8 lose on both boards (one grid
  dimension of 1-2 Tensix cores shares `B` at most 2-fold).
