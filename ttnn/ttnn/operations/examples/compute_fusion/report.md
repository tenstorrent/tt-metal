# Compute fusion vs L1 round-trips — single-core report

box=bgd-lab-t3003-special-mstaletovic-for-reservation-40918  arch=Arch.WORMHOLE_B0  cores=1  placement=single-core sharded-L1  N=5 (median)  kernel-iters=100 (steady-state)

Metric: DEVICE KERNEL DURATION [ns] per expression evaluation. Speedup = unfused / variant.

| Scenario | Tiles | Block | Variant | Median ns | Std/med | Speedup vs unfused |
|---|---:|---:|---|---:|---:|---:|
| sfpu_chain | 4 | 1 | fused | 7929.6 | 0.1% | 1.07x |
| sfpu_chain | 4 | 1 | unfused | 8508.2 | 0.0% | 1.00x |
| sfpu_chain | 4 | 4 | fused | 7926.5 | 0.0% | 1.12x |
| sfpu_chain | 4 | 4 | unfused | 8854.6 | 0.0% | 1.00x |
| sfpu_chain | 16 | 1 | fused | 30978.2 | 0.0% | 1.04x |
| sfpu_chain | 16 | 1 | unfused | 32223.8 | 0.0% | 1.00x |
| sfpu_chain | 16 | 4 | fused | 30683.7 | 0.0% | 1.06x |
| sfpu_chain | 16 | 4 | unfused | 32530.0 | 0.0% | 1.00x |
| sfpu_chain | 64 | 1 | fused | 123184.6 | 0.0% | 1.03x |
| sfpu_chain | 64 | 1 | unfused | 127084.2 | 0.0% | 1.00x |
| sfpu_chain | 64 | 4 | fused | 121621.1 | 0.0% | 1.05x |
| sfpu_chain | 64 | 4 | unfused | 127218.8 | 0.0% | 1.00x |
| fpu_sfpu | 4 | 1 | dstreuse | 4736.3 | 0.0% | 0.97x |
| fpu_sfpu | 4 | 1 | sfpu | 7405.1 | 0.0% | 0.62x |
| fpu_sfpu | 4 | 1 | unfused | 4599.2 | 0.0% | 1.00x |
| fpu_sfpu | 4 | 4 | dstreuse | 4716.8 | 0.0% | 1.02x |
| fpu_sfpu | 4 | 4 | sfpu | 7410.1 | 0.1% | 0.65x |
| fpu_sfpu | 4 | 4 | unfused | 4828.3 | 0.0% | 1.00x |
| fpu_sfpu | 16 | 1 | dstreuse | 18193.1 | 0.0% | 0.94x |
| fpu_sfpu | 16 | 1 | sfpu | 29054.6 | 0.0% | 0.59x |
| fpu_sfpu | 16 | 1 | unfused | 17154.5 | 0.0% | 1.00x |
| fpu_sfpu | 16 | 4 | dstreuse | 17841.9 | 0.0% | 0.97x |
| fpu_sfpu | 16 | 4 | sfpu | 29770.9 | 0.1% | 0.58x |
| fpu_sfpu | 16 | 4 | unfused | 17327.3 | 0.0% | 1.00x |
| fpu_sfpu | 64 | 1 | dstreuse | 72048.9 | 0.0% | 0.94x |
| fpu_sfpu | 64 | 1 | sfpu | 115616.9 | 0.0% | 0.58x |
| fpu_sfpu | 64 | 1 | unfused | 67395.0 | 0.0% | 1.00x |
| fpu_sfpu | 64 | 4 | dstreuse | 70241.7 | 0.0% | 0.96x |
| fpu_sfpu | 64 | 4 | sfpu | 113978.8 | 0.1% | 0.59x |
| fpu_sfpu | 64 | 4 | unfused | 67316.6 | 0.0% | 1.00x |
| reduce_recip | 4 | 1 | fused | 2554.5 | 0.1% | 1.07x |
| reduce_recip | 4 | 1 | unfused | 2736.0 | 0.1% | 1.00x |
| reduce_recip | 16 | 1 | fused | 4428.7 | 0.1% | 1.04x |
| reduce_recip | 16 | 1 | unfused | 4606.8 | 0.4% | 1.00x |
| reduce_recip | 64 | 1 | fused | 11913.9 | 0.0% | 1.01x |
| reduce_recip | 64 | 1 | unfused | 12090.5 | 0.0% | 1.00x |

## Regimes (Wormhole B0 n150), `test_compute_fusion_regimes`
11 interleaved trials per variant, kernel-iters 100, ns per evaluation; three runs identical to within 0.1 percent.

| Scenario | n tiles | blk | baseline | median ns | lever | median ns | speedup | baseline min..max | lever min..max |
|---|---:|---:|---|---:|---|---:|---:|---|---|
| sfpu_chain | 4 | 4 | unfused | 9674 | fused | 8632 | 1.12x | 9671..9679 | 8631..8634 |
| fpu_sfpu | 64 | 1 | unfused | 77734 | dstreuse | 84105 | 0.92x | 77708..77746 | 83856..84816 |

Extra reading (not asserted): `reduce_recip` n=64, unfused 5284 -> fused 5099 ns = 1.04x (11 trials).
Absolute times at n=64 differ from the original sweep table above (fpu_sfpu unfused 67395 ns then, 77734 ns now; reduce_recip unfused 12090 ns then, 5284 ns now),
so the current kernel library/helper code is not the one that produced the older table; the qualitative rule (SFPU consumer fuses, FPU consumer loses) still holds, with dstreuse now 0.92x instead of 0.94x.

## Blackhole p150b 11x10 — bh-50-special-adamjanovic-for-reservation-188663

| stamp | value |
|---|---|
| arch / board | Blackhole p150b, compute grid 11×10 = 110 Tensix cores (card 5, fw 19.7.0), AICLK 1350 MHz (profiler `CHIP_FREQ`); this test uses 1 Tensix core |
| metric / method | DEVICE KERNEL DURATION [ns] per expression evaluation; `test_compute_fusion_device_perf` (N=5 median, kernel-iters 100), `test_compute_fusion_regimes` (11 interleaved trials, kernel-iters 100, 3 passes) and `test_compute_fusion_per_call` (ns per call, see below) |

### Sweep (`test_compute_fusion_device_perf`)

| Scenario | Tiles | Block | Variant | Median ns | Std/med | Speedup vs unfused |
|---|---:|---:|---|---:|---:|---:|
| sfpu_chain | 4 | 1 | fused | 5719.7 | 0.0% | 1.07x |
| sfpu_chain | 4 | 1 | unfused | 6108.2 | 0.0% | 1.00x |
| sfpu_chain | 4 | 4 | fused | 5666.0 | 0.0% | 1.12x |
| sfpu_chain | 4 | 4 | unfused | 6319.0 | 0.0% | 1.00x |
| sfpu_chain | 16 | 1 | fused | 22401.2 | 0.0% | 1.03x |
| sfpu_chain | 16 | 1 | unfused | 23127.1 | 0.0% | 1.00x |
| sfpu_chain | 16 | 4 | fused | 21865.2 | 0.0% | 1.05x |
| sfpu_chain | 16 | 4 | unfused | 22983.5 | 0.0% | 1.00x |
| sfpu_chain | 64 | 1 | fused | 89109.6 | 0.0% | 1.02x |
| sfpu_chain | 64 | 1 | unfused | 91218.8 | 0.0% | 1.00x |
| sfpu_chain | 64 | 4 | fused | 86629.5 | 0.0% | 1.03x |
| sfpu_chain | 64 | 4 | unfused | 89591.9 | 0.0% | 1.00x |
| fpu_sfpu | 4 | 1 | dstreuse | 3770.2 | 0.0% | 0.96x |
| fpu_sfpu | 4 | 1 | sfpu | 5538.2 | 0.0% | 0.65x |
| fpu_sfpu | 4 | 1 | unfused | 3602.7 | 0.0% | 1.00x |
| fpu_sfpu | 4 | 4 | dstreuse | 3735.2 | 0.0% | 0.99x |
| fpu_sfpu | 4 | 4 | sfpu | 5495.4 | 0.0% | 0.67x |
| fpu_sfpu | 4 | 4 | unfused | 3708.9 | 0.0% | 1.00x |
| fpu_sfpu | 16 | 1 | dstreuse | 14679.0 | 0.0% | 0.93x |
| fpu_sfpu | 16 | 1 | sfpu | 21762.5 | 0.0% | 0.63x |
| fpu_sfpu | 16 | 1 | unfused | 13681.8 | 0.0% | 1.00x |
| fpu_sfpu | 16 | 4 | dstreuse | 14234.5 | 0.0% | 0.96x |
| fpu_sfpu | 16 | 4 | sfpu | 21300.4 | 0.0% | 0.64x |
| fpu_sfpu | 16 | 4 | unfused | 13636.6 | 0.0% | 1.00x |
| fpu_sfpu | 64 | 1 | dstreuse | 58304.9 | 0.0% | 0.93x |
| fpu_sfpu | 64 | 1 | sfpu | 86649.4 | 0.0% | 0.62x |
| fpu_sfpu | 64 | 1 | unfused | 54001.8 | 0.0% | 1.00x |
| fpu_sfpu | 64 | 4 | dstreuse | 56172.3 | 0.0% | 0.95x |
| fpu_sfpu | 64 | 4 | sfpu | 84504.2 | 0.0% | 0.63x |
| fpu_sfpu | 64 | 4 | unfused | 53312.9 | 0.0% | 1.00x |
| fpu_chain | 4 | 1 | dstreuse | 767.7 | 0.0% | 0.89x |
| fpu_chain | 4 | 1 | unfused | 679.8 | 0.0% | 1.00x |
| fpu_chain | 4 | 4 | dstreuse | 726.0 | 0.0% | 0.98x |
| fpu_chain | 4 | 4 | unfused | 710.5 | 0.0% | 1.00x |
| fpu_chain | 16 | 1 | dstreuse | 2604.8 | 0.0% | 0.75x |
| fpu_chain | 16 | 1 | unfused | 1965.6 | 0.0% | 1.00x |
| fpu_chain | 16 | 4 | dstreuse | 2222.4 | 0.0% | 0.79x |
| fpu_chain | 16 | 4 | unfused | 1752.4 | 0.0% | 1.00x |
| fpu_chain | 64 | 1 | dstreuse | 9947.1 | 0.0% | 0.71x |
| fpu_chain | 64 | 1 | unfused | 7096.2 | 0.0% | 1.00x |
| fpu_chain | 64 | 4 | dstreuse | 8168.9 | 0.0% | 0.72x |
| fpu_chain | 64 | 4 | unfused | 5882.1 | 0.0% | 1.00x |
| reduce_recip | 4 | 1 | fused | 542.9 | 0.0% | 1.17x |
| reduce_recip | 4 | 1 | unfused | 637.7 | 0.2% | 1.00x |
| reduce_recip | 16 | 1 | fused | 977.8 | 0.2% | 1.10x |
| reduce_recip | 16 | 1 | unfused | 1074.9 | 0.1% | 1.00x |
| reduce_recip | 64 | 1 | fused | 2720.8 | 0.1% | 1.04x |
| reduce_recip | 64 | 1 | unfused | 2817.4 | 0.0% | 1.00x |

### Regimes (`test_compute_fusion_regimes`, 11 interleaved trials, kernel-iters 100, 3 passes)

Median of the three passes' medians; min..max over every trial of the three passes. The speedup was identical to
within 0.001x across passes.

| Scenario | n tiles | blk | baseline | median ns | lever | median ns | speedup | verdict | baseline min..max | lever min..max |
|---|---:|---:|---|---:|---|---:|---:|---|---|---|
| sfpu_chain | 4 | 4 | unfused | 6319 | fused | 5666 | 1.12x | helps | 6319..6320 | 5666..5669 |
| fpu_sfpu | 64 | 1 | unfused | 54002 | dstreuse | 58305 | 0.93x | does not help (loses) | 54002..54011 | 58305..58309 |
| fpu_chain | 1 | 1 | unfused | 339 | dstreuse | 298 | 1.14x | helps | 338..342 | 298..298 |
| fpu_chain | 4 | 4 | unfused | 711 | dstreuse | 726 | 0.98x | does not help (about even) | 710..711 | 726..726 |
| fpu_chain | 64 | 4 | unfused | 5882 | dstreuse | 8169 | 0.72x | does not help (loses) | 5881..5903 | 8169..8175 |

### Work per call (`test_compute_fusion_per_call`)

Each launch does 768 tiles as 768 / n calls of n tiles (one call = one pass of the expression over n tiles, per-op
init re-run each call); ns per call = DEVICE KERNEL DURATION ÷ calls per launch. 5 interleaved trials, median.
Correctness: every variant vs a torch golden with the intermediate rounded to bf16 (`rtol = atol = 1/64`);
`dstreuse` vs `unfused` max abs difference = 0 in every case (`fp32_dest_acc_en = False`).

| Scenario | Tiles per call | Block | Calls per launch | Variant | ns per call | ns per tile | Std/med | Speedup vs unfused | max abs diff vs unfused |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| fpu_chain | 1 | 1 | 768 | dstreuse | 295.8 | 295.8 | 0.0% | 1.133x | 0 |
| fpu_chain | 1 | 1 | 768 | unfused | 335.2 | 335.2 | 0.4% | 1.000x |  |
| fpu_chain | 2 | 1 | 384 | dstreuse | 458.4 | 229.2 | 0.0% | 0.996x | 0 |
| fpu_chain | 2 | 1 | 384 | unfused | 456.7 | 228.4 | 0.0% | 1.000x |  |
| fpu_chain | 2 | 2 | 384 | dstreuse | 438.8 | 219.4 | 0.0% | 1.032x | 0 |
| fpu_chain | 2 | 2 | 384 | unfused | 452.9 | 226.4 | 0.0% | 1.000x |  |
| fpu_chain | 4 | 1 | 192 | dstreuse | 766.7 | 191.7 | 0.2% | 0.884x | 0 |
| fpu_chain | 4 | 1 | 192 | unfused | 677.7 | 169.4 | 0.0% | 1.000x |  |
| fpu_chain | 4 | 4 | 192 | dstreuse | 724.9 | 181.2 | 0.0% | 0.978x | 0 |
| fpu_chain | 4 | 4 | 192 | unfused | 708.6 | 177.2 | 0.0% | 1.000x |  |
| fpu_chain | 6 | 1 | 128 | dstreuse | 1074.7 | 179.1 | 0.0% | 0.834x | 0 |
| fpu_chain | 6 | 1 | 128 | unfused | 896.7 | 149.4 | 0.2% | 1.000x |  |
| fpu_chain | 6 | 4 | 128 | dstreuse | 980.2 | 163.4 | 0.2% | 0.885x | 0 |
| fpu_chain | 6 | 4 | 128 | unfused | 867.4 | 144.6 | 0.0% | 1.000x |  |
| fpu_chain | 8 | 1 | 96 | dstreuse | 1380.4 | 172.6 | 0.0% | 0.800x | 0 |
| fpu_chain | 8 | 1 | 96 | unfused | 1105.0 | 138.1 | 0.1% | 1.000x |  |
| fpu_chain | 8 | 4 | 96 | dstreuse | 1228.3 | 153.5 | 0.0% | 0.866x | 0 |
| fpu_chain | 8 | 4 | 96 | unfused | 1064.1 | 133.0 | 0.0% | 1.000x |  |
| fpu_chain | 16 | 1 | 48 | dstreuse | 2606.5 | 162.9 | 0.0% | 0.756x | 0 |
| fpu_chain | 16 | 1 | 48 | unfused | 1969.8 | 123.1 | 0.0% | 1.000x |  |
| fpu_chain | 16 | 4 | 48 | dstreuse | 2224.9 | 139.1 | 0.0% | 0.790x | 0 |
| fpu_chain | 16 | 4 | 48 | unfused | 1756.7 | 109.8 | 0.0% | 1.000x |  |
| fpu_chain | 32 | 1 | 24 | dstreuse | 5069.0 | 158.4 | 0.0% | 0.727x | 0 |
| fpu_chain | 32 | 1 | 24 | unfused | 3685.7 | 115.2 | 0.1% | 1.000x |  |
| fpu_chain | 32 | 4 | 24 | dstreuse | 4211.4 | 131.6 | 0.0% | 0.746x | 0 |
| fpu_chain | 32 | 4 | 24 | unfused | 3142.8 | 98.2 | 0.0% | 1.000x |  |
| fpu_chain | 64 | 1 | 12 | dstreuse | 9984.2 | 156.0 | 0.0% | 0.714x | 0 |
| fpu_chain | 64 | 1 | 12 | unfused | 7126.7 | 111.4 | 0.0% | 1.000x |  |
| fpu_chain | 64 | 4 | 12 | dstreuse | 8188.0 | 127.9 | 0.0% | 0.722x | 0 |
| fpu_chain | 64 | 4 | 12 | unfused | 5911.5 | 92.4 | 0.0% | 1.000x |  |
| fpu_sfpu | 1 | 1 | 768 | dstreuse | 1032.0 | 1032.0 | 0.0% | 1.034x | 0 |
| fpu_sfpu | 1 | 1 | 768 | sfpu | 1468.5 | 1468.5 | 0.0% | 0.727x |  |
| fpu_sfpu | 1 | 1 | 768 | unfused | 1066.9 | 1066.9 | 0.0% | 1.000x |  |
| fpu_sfpu | 2 | 1 | 384 | dstreuse | 1950.7 | 975.4 | 0.0% | 0.984x | 0 |
| fpu_sfpu | 2 | 1 | 384 | sfpu | 2834.0 | 1417.0 | 0.0% | 0.677x |  |
| fpu_sfpu | 2 | 1 | 384 | unfused | 1918.6 | 959.3 | 0.0% | 1.000x |  |
| fpu_sfpu | 2 | 2 | 384 | dstreuse | 1922.5 | 961.3 | 0.0% | 1.006x | 0 |
| fpu_sfpu | 2 | 2 | 384 | sfpu | 2805.8 | 1402.9 | 0.0% | 0.689x |  |
| fpu_sfpu | 2 | 2 | 384 | unfused | 1933.2 | 966.6 | 0.1% | 1.000x |  |
| fpu_sfpu | 4 | 1 | 192 | dstreuse | 3769.5 | 942.4 | 0.0% | 0.956x | 0 |
| fpu_sfpu | 4 | 1 | 192 | sfpu | 5536.9 | 1384.2 | 0.0% | 0.651x |  |
| fpu_sfpu | 4 | 1 | 192 | unfused | 3602.0 | 900.5 | 0.0% | 1.000x |  |
| fpu_sfpu | 4 | 4 | 192 | dstreuse | 3734.3 | 933.6 | 0.0% | 0.993x | 0 |
| fpu_sfpu | 4 | 4 | 192 | sfpu | 5494.5 | 1373.6 | 0.0% | 0.675x |  |
| fpu_sfpu | 4 | 4 | 192 | unfused | 3707.8 | 926.9 | 0.0% | 1.000x |  |
| fpu_sfpu | 6 | 1 | 128 | dstreuse | 5589.0 | 931.5 | 0.0% | 0.945x | 0 |
| fpu_sfpu | 6 | 1 | 128 | sfpu | 8241.3 | 1373.5 | 0.0% | 0.641x |  |
| fpu_sfpu | 6 | 1 | 128 | unfused | 5281.5 | 880.2 | 0.0% | 1.000x |  |
| fpu_sfpu | 6 | 4 | 128 | dstreuse | 5479.4 | 913.2 | 0.0% | 0.969x | 0 |
| fpu_sfpu | 6 | 4 | 128 | sfpu | 8127.2 | 1354.5 | 0.0% | 0.653x |  |
| fpu_sfpu | 6 | 4 | 128 | unfused | 5309.6 | 884.9 | 0.0% | 1.000x |  |
| fpu_sfpu | 8 | 1 | 96 | dstreuse | 7406.4 | 925.8 | 0.0% | 0.940x | 0 |
| fpu_sfpu | 8 | 1 | 96 | sfpu | 10944.7 | 1368.1 | 0.0% | 0.636x |  |
| fpu_sfpu | 8 | 1 | 96 | unfused | 6961.1 | 870.1 | 0.0% | 1.000x |  |
| fpu_sfpu | 8 | 4 | 96 | dstreuse | 7243.6 | 905.5 | 0.0% | 0.969x | 0 |
| fpu_sfpu | 8 | 4 | 96 | sfpu | 10770.0 | 1346.2 | 0.0% | 0.652x |  |
| fpu_sfpu | 8 | 4 | 96 | unfused | 7022.4 | 877.8 | 0.0% | 1.000x |  |
| fpu_sfpu | 16 | 1 | 48 | dstreuse | 14679.9 | 917.5 | 0.0% | 0.932x | 0 |
| fpu_sfpu | 16 | 1 | 48 | sfpu | 21764.6 | 1360.3 | 0.0% | 0.629x |  |
| fpu_sfpu | 16 | 1 | 48 | unfused | 13683.4 | 855.2 | 0.0% | 1.000x |  |
| fpu_sfpu | 16 | 4 | 48 | dstreuse | 14236.8 | 889.8 | 0.0% | 0.958x | 0 |
| fpu_sfpu | 16 | 4 | 48 | sfpu | 21302.9 | 1331.4 | 0.0% | 0.640x |  |
| fpu_sfpu | 16 | 4 | 48 | unfused | 13639.0 | 852.4 | 0.0% | 1.000x |  |
| fpu_sfpu | 32 | 1 | 24 | dstreuse | 29225.5 | 913.3 | 0.0% | 0.928x | 0 |
| fpu_sfpu | 32 | 1 | 24 | sfpu | 43399.6 | 1356.2 | 0.0% | 0.625x |  |
| fpu_sfpu | 32 | 1 | 24 | unfused | 27128.0 | 847.8 | 0.0% | 1.000x |  |
| fpu_sfpu | 32 | 4 | 24 | dstreuse | 28220.2 | 881.9 | 0.0% | 0.952x | 0 |
| fpu_sfpu | 32 | 4 | 24 | sfpu | 42372.8 | 1324.1 | 0.0% | 0.634x |  |
| fpu_sfpu | 32 | 4 | 24 | unfused | 26870.0 | 839.7 | 0.0% | 1.000x |  |
| fpu_sfpu | 64 | 1 | 12 | dstreuse | 58315.2 | 911.2 | 0.0% | 0.926x | 0 |
| fpu_sfpu | 64 | 1 | 12 | sfpu | 86667.2 | 1354.2 | 0.0% | 0.623x |  |
| fpu_sfpu | 64 | 1 | 12 | unfused | 54014.8 | 844.0 | 0.0% | 1.000x |  |
| fpu_sfpu | 64 | 4 | 12 | dstreuse | 56184.9 | 877.9 | 0.0% | 0.949x | 0 |
| fpu_sfpu | 64 | 4 | 12 | sfpu | 84519.9 | 1320.6 | 0.0% | 0.631x |  |
| fpu_sfpu | 64 | 4 | 12 | unfused | 53329.9 | 833.3 | 0.0% | 1.000x |  |

### Reading it
- Same verdicts as WH B0 n150 for the SFPU/FPU rule: fuse when the consumer is an SFPU op (`sfpu_chain` 1.02–1.12x,
  `reduce_recip` 1.04–1.17x), keep the L1 round-trip when it is an FPU op (`fpu_sfpu` `dstreuse` 0.93–0.99x), never
  move an FPU multiply onto the SFPU (`sfpu` 0.62–0.67x). `blk=4` vs `blk=1` stays a second-order effect.
- Absolute times are ~0.7x of WH B0 n150's regime numbers (`fpu_sfpu` n=64 unfused 54002 vs 77734 ns), so the
  fixed saving from fusing `sfpu_chain` at 4 tiles is ~0.65 µs on BH p150b vs ~1.04 µs on WH B0 n150.
- FPU → FPU chain (`fpu_chain`): DEST reuse wins at 1 tile per call (1.13–1.14x) and at 2 tiles per call with
  block 2 (1.03x); it is about even at 2 tiles with block 1 (1.00x) and 4 tiles with block 4 (0.98x), and loses
  beyond (0.88x at 4 tiles block 1, 0.83–0.88x at 6, 0.71–0.72x at 64).
- Straight-line fits (blk 1 from n = 1 and 64; blk 4 from n = 4 and 64): `unfused` ~227 / ~362 ns fixed per call
  + ~108 / ~87 ns per tile; `dstreuse` ~142 / ~227 ns fixed + ~154 / ~124 ns per tile. DEST reuse saves the second
  pass's fixed cost (~85–134 ns per call) and pays ~38–46 ns more per tile (a DEST→SrcA move and a DEST face clear
  before the multiply on each of the 4 faces), so crossover ≈ 85 / 46 ≈ 1.9 tiles (blk 1), 134 / 38 ≈ 3.6 tiles
  (blk 4).
- `fpu_sfpu` (SFPU sqrt producer): 1.03x at 1 tile per call, 1.01x at 2 tiles (blk 2), does not help from 2 tiles at
  blk 1 and everywhere from 4 tiles (0.93–0.99x). The sqrt pass costs ~0.8 µs per tile, so the saved fixed cost is
  small.
