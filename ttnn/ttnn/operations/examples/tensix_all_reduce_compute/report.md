# All-reduce compute accumulation report

box=bgd-lab-t3003-special-mstaletovic-for-reservation-40918  arch=Arch.WORMHOLE_B0  N=5 (median)  kernel-iters=100  num-tiles=6

| Blocks | Method | Median ns/reduction | Std / median | vs SFPU serial |
|---:|---|---:|---:|---:|
| 2 | sfpu_serial_bf16 | 2066.2 | 0.1% | 1.00x |
| 2 | fpu_dest_reuse_bf16 | 826.6 | 0.8% | 2.50x |
| 2 | fpu_dest_reuse_fp32 | 766.1 | 0.1% | 2.70x |
| 4 | sfpu_serial_bf16 | 5099.0 | 0.1% | 1.00x |
| 4 | fpu_dest_reuse_bf16 | 1228.4 | 0.1% | 4.15x |
| 4 | fpu_dest_reuse_fp32 | 1112.6 | 0.2% | 4.58x |
| 8 | sfpu_serial_bf16 | 11171.9 | 0.0% | 1.00x |
| 8 | fpu_dest_reuse_bf16 | 2006.8 | 0.2% | 5.57x |
| 8 | fpu_dest_reuse_fp32 | 1888.1 | 0.3% | 5.92x |
| 16 | sfpu_serial_bf16 | 23313.8 | 0.0% | 1.00x |
| 16 | fpu_dest_reuse_bf16 | 3569.0 | 0.2% | 6.53x |
| 16 | fpu_dest_reuse_fp32 | 3455.4 | 0.1% | 6.75x |

## Regime check (Wormhole B0 n150)

`test_tensix_all_reduce_compute_regimes`, interleaved A/B, median of 11 retained trials (min-max in
brackets), ns per reduction. Three runs:

| Case | Baseline | Lever | Run | baseline ns | lever ns | speedup |
|---|---|---|---:|---|---|---:|
| 8 blocks x 6 tiles, ki=100 | sfpu_serial_bf16 | fpu_dest_reuse_fp32 | 1 | 11178.4 [11169.1-11180.1] | 1898.8 [1868.7-1911.8] | 5.887x |
| | | | 2 | 11178.2 [11169.2-11180.4] | 1900.8 [1868.7-1914.1] | 5.881x |
| | | | 3 | 11178.4 [11169.1-11180.0] | 1904.8 [1884.9-1914.0] | 5.868x |
| 2 blocks x 1 tile, ki=1 | sfpu_serial_bf16 | fpu_dest_reuse_fp32 | 1 | 783.0 [775.0-803.0] | 568.0 [559.0-583.0] | 1.379x |
| | | | 2 | 783.0 [773.0-800.0] | 570.0 [556.0-586.0] | 1.374x |
| | | | 3 | 783.0 [772.0-788.0] | 570.0 [545.0-589.0] | 1.374x |
| 16 blocks x 6 tiles, ki=100 | fpu_dest_reuse_bf16 | fpu_dest_reuse_fp32 | 1 | 3610.9 [3580.1-3660.0] | 3491.6 [3455.4-3499.9] | 1.034x |
| | | | 2 | 3616.9 [3580.9-3663.0] | 3491.3 [3455.0-3499.7] | 1.036x |
| | | | 3 | 3611.0 [3579.7-3658.0] | 3491.2 [3454.9-3522.1] | 1.034x |

## Blackhole p150b 11x10 — bh-50-special-adamjanovic-for-reservation-188663

| stamp | value |
|---|---|
| arch / board | Blackhole p150b, compute grid 11×10 = 110 Tensix cores (1 used), AICLK 1350 MHz |
| metric / method | ns per reduction from DEVICE KERNEL DURATION; `test_tensix_all_reduce_compute_device_perf` (N=5 median, kernel-iters 100, 6 tiles) and `test_tensix_all_reduce_compute_regimes` (interleaved A/B, median of 11 retained trials, three passes) |

### Sweep (`test_tensix_all_reduce_compute_device_perf`)

box=bh-50-special-adamjanovic-for-reservation-188663  arch=Arch.BLACKHOLE  N=5 (median)  kernel-iters=100  num-tiles=6

| Blocks | Method | Median ns/reduction | Std / median | vs SFPU serial |
|---:|---|---:|---:|---:|
| 2 | sfpu_serial_bf16 | 1284.1 | 0.0% | 1.00x |
| 2 | fpu_dest_reuse_bf16 | 332.8 | 0.0% | 3.86x |
| 2 | fpu_dest_reuse_fp32 | 328.9 | 0.1% | 3.90x |
| 4 | sfpu_serial_bf16 | 3167.3 | 0.0% | 1.00x |
| 4 | fpu_dest_reuse_bf16 | 456.3 | 0.2% | 6.94x |
| 4 | fpu_dest_reuse_fp32 | 470.4 | 0.4% | 6.73x |
| 8 | sfpu_serial_bf16 | 6933.4 | 0.0% | 1.00x |
| 8 | fpu_dest_reuse_bf16 | 691.0 | 0.0% | 10.03x |
| 8 | fpu_dest_reuse_fp32 | 735.1 | 0.1% | 9.43x |
| 16 | sfpu_serial_bf16 | 14471.1 | 0.1% | 1.00x |
| 16 | fpu_dest_reuse_bf16 | 1159.3 | 0.2% | 12.48x |
| 16 | fpu_dest_reuse_fp32 | 1257.2 | 0.0% | 11.51x |

### Regimes (`test_tensix_all_reduce_compute_regimes`, three passes)

| Case | Baseline | Lever | Pass | baseline ns | lever ns | speedup |
|---|---|---|---:|---|---|---:|
| 8 blocks x 6 tiles, ki=100 | sfpu_serial_bf16 | fpu_dest_reuse_fp32 | 1 | 6936.5 [6933.2-6936.7] | 734.9 [729.8-735.4] | 9.438x |
| | | | 2 | 6936.5 [6933.2-6936.7] | 735.0 [729.5-735.5] | 9.437x |
| | | | 3 | 6936.5 [6933.3-6936.6] | 735.0 [729.5-735.5] | 9.437x |
| 2 blocks x 1 tile, ki=1 | sfpu_serial_bf16 | fpu_dest_reuse_fp32 | 1 | 464.0 [442.0-504.0] | 344.0 [327.0-411.0] | 1.349x |
| | | | 2 | 470.0 [447.0-502.0] | 345.0 [332.0-401.0] | 1.362x |
| | | | 3 | 467.0 [445.0-496.0] | 342.0 [317.0-401.0] | 1.365x |
| 16 blocks x 6 tiles, ki=100 | fpu_dest_reuse_bf16 | fpu_dest_reuse_fp32 | 1 | 1159.3 [1159.1-1166.0] | 1257.2 [1256.9-1258.8] | 0.922x |
| | | | 2 | 1159.3 [1159.2-1165.8] | 1257.3 [1257.0-1258.6] | 0.922x |
| | | | 3 | 1159.3 [1159.2-1159.4] | 1257.2 [1257.0-1258.8] | 0.922x |

### Reading it

- Same verdicts as WH B0 n150, larger factors: 9.44x vs 5.89x at 8 blocks, 11.51x vs 6.75x at 16. The FPU
  path is 2.6x faster than on WH B0 (735 vs 1888 ns at 8 blocks), the SFPU baseline only 1.6x (6933 vs
  11172 ns), against a 1.35x AICLK ratio.
- FP32 DST is slower than BF16 DST from 4 blocks up (0.92x at 16 blocks in the regime test; 1.03-1.08x more
  ns in the sweep), where WH B0 measured it 3-8% faster. Pick BF16 DST on BH p150b only if the precision
  loss is acceptable; it is a <= 8% effect either way.
- The single-launch 2 x 1 case still helps (1.35-1.37x; WH B0 1.38x): there is no crossover on either board.
