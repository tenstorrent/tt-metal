# All-reduce ring transport cost report

box=bgd-lab-t3003-special-mstaletovic-for-reservation-40918  arch=Arch.WORMHOLE_B0  N=5 (median)  kernel-iters=100

| Placement | Group | Groups | Tiles | Payload | NoC0 sem ns | NoC0 payload ns | NoC1 sem ns | NoC1 payload ns | NoC1 / NoC0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| half_rows | 1x4 | 16 | 1 | 2048 B | 210.6 | 1020.3 | 345.1 | 2047.2 | 2.01x |
| half_rows | 1x4 | 16 | 6 | 12288 B | 215.0 | 4267.7 | 349.0 | 10426.1 | 2.44x |
| half_rows | 1x4 | 16 | 24 | 49152 B | 226.6 | 16930.9 | 363.6 | 41731.6 | 2.46x |
| whole_rows | 1x8 | 8 | 1 | 2048 B | 405.1 | 1974.1 | 872.9 | 5105.9 | 2.59x |
| whole_rows | 1x8 | 8 | 6 | 12288 B | 393.8 | 4335.5 | 876.3 | 26300.1 | 6.07x |
| whole_rows | 1x8 | 8 | 24 | 49152 B | 405.6 | 12776.9 | 889.6 | 103488.4 | 8.10x |
| whole_columns | 8x1 | 8 | 1 | 2048 B | 417.7 | 2105.5 | 973.2 | 5089.8 | 2.42x |
| whole_columns | 8x1 | 8 | 6 | 12288 B | 410.0 | 4487.7 | 986.8 | 27566.4 | 6.14x |
| whole_columns | 8x1 | 8 | 24 | 49152 B | 422.6 | 12941.8 | 989.9 | 105408.4 | 8.14x |
| two_rows | 2x8 | 4 | 1 | 2048 B | 1378.9 | 9580.4 | 1373.0 | 9635.0 | 1.01x |
| two_rows | 2x8 | 4 | 6 | 12288 B | 1346.4 | 47173.5 | 1376.9 | 48551.2 | 1.03x |
| two_rows | 2x8 | 4 | 24 | 49152 B | 1376.1 | 184519.1 | 1364.8 | 192617.2 | 1.04x |

## Regime check (Wormhole B0 n150)

`test_tensix_all_reduce_ring_transport_regimes`, baseline `payload_ring_noc1`, lever `payload_ring`,
6 tiles (12288 B), kernel-iters=20, interleaved A/B, median of 11 retained trials (min-max in
brackets), ns per ring round. Three runs:

| Group | Groups | Run | NoC1 ns | NoC0 ns | NoC1 / NoC0 |
|---|---:|---:|---|---|---:|
| 1x8 | 8 | 1 | 26377.8 [26341.8-26481.0] | 4364.4 [4362.2-4376.9] | 6.044x |
| 1x8 | 8 | 2 | 26373.0 [26324.2-26477.1] | 4363.8 [4362.1-4380.4] | 6.044x |
| 1x8 | 8 | 3 | 26356.5 [26348.1-26488.2] | 4364.5 [4362.8-4377.3] | 6.039x |
| 2x8 | 4 | 1 | 48923.2 [48826.7-49083.5] | 47472.7 [47305.8-47607.3] | 1.031x |
| 2x8 | 4 | 2 | 48921.8 [48831.2-49039.2] | 47488.4 [47263.4-47806.1] | 1.030x |
| 2x8 | 4 | 3 | 48915.6 [48801.1-49054.2] | 47527.2 [47334.9-47632.9] | 1.029x |

## Blackhole p150b 11x10 — bh-50-special-adamjanovic-for-reservation-188663

| stamp | value |
|---|---|
| arch / board | Blackhole p150b, compute grid 11×10 = 110 Tensix cores, AICLK 1350 MHz |
| metric / method | ns per ring round from DEVICE KERNEL DURATION; `test_tensix_all_reduce_ring_transport_device_perf` (N=5 median, kernel-iters 100, every placement fills the grid as far as its group shape tiles it) and `test_tensix_all_reduce_ring_transport_regimes` (kernel-iters 20, interleaved A/B, median of 11 retained trials, three passes) |

### Sweep (`test_tensix_all_reduce_ring_transport_device_perf`)

box=bh-50-special-adamjanovic-for-reservation-188663  arch=Arch.BLACKHOLE  N=5 (median)  kernel-iters=100

| Placement | Group | Groups | Tiles | Payload | NoC0 sem ns | NoC0 payload ns | NoC1 sem ns | NoC1 payload ns | NoC1 / NoC0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| half_rows | 1x5 | 20 | 1 | 2048 B | 246.1 | 1022.6 | 519.9 | 1533.1 | 1.50x |
| half_rows | 1x5 | 20 | 6 | 12288 B | 247.4 | 2308.6 | 520.8 | 7024.8 | 3.04x |
| half_rows | 1x5 | 20 | 24 | 49152 B | 251.4 | 8716.0 | 526.5 | 27144.1 | 3.11x |
| whole_rows | 1x11 | 10 | 1 | 2048 B | 470.9 | 2395.4 | 1405.5 | 4221.8 | 1.76x |
| whole_rows | 1x11 | 10 | 6 | 12288 B | 472.1 | 3690.2 | 1406.7 | 21146.1 | 5.73x |
| whole_rows | 1x11 | 10 | 24 | 49152 B | 476.1 | 8337.8 | 1411.6 | 80991.3 | 9.71x |
| whole_columns | 10x1 | 11 | 1 | 2048 B | 404.4 | 1843.2 | 986.5 | 3322.6 | 1.80x |
| whole_columns | 10x1 | 11 | 6 | 12288 B | 406.1 | 2998.1 | 987.2 | 16135.6 | 5.38x |
| whole_columns | 10x1 | 11 | 24 | 49152 B | 410.9 | 7180.3 | 992.4 | 61895.4 | 8.62x |
| two_rows | 2x11 | 5 | 1 | 2048 B | 1922.6 | 7387.6 | 1936.0 | 7376.5 | 1.00x |
| two_rows | 2x11 | 5 | 6 | 12288 B | 1923.7 | 40203.9 | 1938.5 | 40159.1 | 1.00x |
| two_rows | 2x11 | 5 | 24 | 49152 B | 1928.0 | 149311.6 | 1941.0 | 149283.6 | 1.00x |

### Regimes (`test_tensix_all_reduce_ring_transport_regimes`, three passes)

| Group | Groups | Tiles | Pass | NoC1 ns | NoC0 ns | NoC1 / NoC0 |
|---|---:|---:|---:|---|---|---:|
| 1x8 | 8 | 6 | 1 | 10243.9 [10228.0-10272.9] | 2623.2 [2621.1-2625.1] | 3.905x |
| | | | 2 | 10251.5 [10219.3-10263.4] | 2622.7 [2621.8-2626.0] | 3.909x |
| | | | 3 | 10246.0 [10230.2-10277.0] | 2622.8 [2621.0-2625.9] | 3.906x |
| 2x8 | 4 | 6 | 1 | 19666.5 [19623.8-19703.8] | 19466.6 [19412.5-19488.4] | 1.010x |
| | | | 2 | 19678.5 [19636.3-19702.4] | 19449.4 [19420.3-19474.3] | 1.012x |
| | | | 3 | 19671.7 [19612.2-19703.7] | 19470.9 [19432.5-19514.8] | 1.010x |

### Reading it

- Same two verdicts as WH B0 n150 (6.04x / 1.03x): NoC0 wins every 1-D line ring, the 2-row serpentine is
  flat (1.00-1.01x at every payload).
- The `1x8` regime gain is smaller than on WH B0 (3.91x vs 6.04x): NoC1 is 2.6x faster than on WH B0 there
  (10246 vs 26373 ns) but NoC0 only 1.7x (2623 vs 4364 ns). On BH p150b those eight groups occupy columns
  0-7 of the 11-column grid, one group per row.
- Full-width lines grow faster with payload than on WH B0: `1x11` 1.76x / 5.73x / 9.71x at 1 / 6 / 24 tiles
  (WH B0 `1x8`: 2.59x / 6.07x / 8.10x); `10x1` reaches 8.62x at 24 tiles. Half rows (`1x5`) gain least:
  1.50x / 3.04x / 3.11x.
- The semaphore-only skeleton is ~2-3x cheaper on NoC0 than NoC1 for lines (`1x11`: 471 vs 1406 ns) and
  equal for the serpentine (1923 vs 1938 ns), same pattern as WH B0.
