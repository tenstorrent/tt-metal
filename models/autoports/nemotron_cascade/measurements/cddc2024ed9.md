# Integrated stage profile through 32768, cddc2024ed9

Development sweep

| Prefix | Batch | Routed experts summed over layers | Bytes per chip | DRAM ms | Step ms | Gap ms | DRAM utilization |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 1 | 138 | 1627496448 | 3.1787 | 5.5839 | 2.4052 | 56.93% |
| 4096 | 16 | 1290 | 7948985088 | 15.5254 | 25.1389 | 9.6135 | 61.76% |
| 32768 | 1 | 138 | 1715576832 | 3.3507 | 5.8050 | 2.4543 | 57.72% |
| 32768 | 16 | 1211 | 8950555392 | 17.4816 | 27.3856 | 9.9041 | 63.83% |

| Tokens | Projection | FPU s | Elapsed s | Gap s | Tokens/s | FPU utilization |
|---|---:|---:|---:|---:|---:|---:|
| 128 | single head | 0.001304 | 0.056031 | 0.054727 | 2284.44 | 2.33% |
| 4096 | head per chunk | 0.041900 | 0.796476 | 0.754576 | 5142.65 | 5.26% |
| 32768 | head per chunk | 0.410865 | 6.529497 | 6.118632 | 5018.46 | 6.29% |

The useful FPU figures above exclude correction products. Including those products gives the following costs before packing and scheduling losses.


| Tokens | Tile products | FPU s with splits | Extra s | FPU incl. splits |
|---|---:|---:|---:|---:|
| 128 | 6091232 | 0.002625 | 0.001321 | 4.69% |
| 4096 | 196824064 | 0.084827 | 0.042926 | 10.65% |
| 32768 | 1838231552 | 0.792234 | 0.381369 | 12.13% |

| Decode | Stage | Measured µs | Floor µs | Gap µs |
|---|---:|---:|---:|---:|
| B1 at 4096 | MAMBA.decode | 1696.27 | 899.23 | 797.04 |
| B1 at 4096 | ATTENTION.decode | 641.87 | 169.79 | 472.08 |
| B1 at 4096 | MOE.decode | 2980.68 | 1916.81 | 1063.87 |
| B1 at 4096 | vocabulary | 212.90 | 192.87 | 20.03 |
| B16 at 4096 | MAMBA.decode | 4546.79 | 1265.09 | 3281.70 |
| B16 at 4096 | ATTENTION.decode | 1319.56 | 538.43 | 781.13 |
| B16 at 4096 | MOE.decode | 18917.03 | 13528.97 | 5388.06 |
| B16 at 4096 | vocabulary | 217.28 | 192.87 | 24.40 |
| B1 at 32768 | MAMBA.decode | 1700.39 | 899.23 | 801.16 |
| B1 at 32768 | ATTENTION.decode | 879.19 | 341.82 | 537.37 |
| B1 at 32768 | MOE.decode | 2982.89 | 1916.81 | 1066.08 |
| B1 at 32768 | vocabulary | 212.30 | 192.87 | 19.42 |
| B16 at 32768 | MAMBA.decode | 4543.17 | 1265.09 | 3278.08 |
| B16 at 32768 | ATTENTION.decode | 4507.33 | 3290.94 | 1216.39 |
| B16 at 32768 | MOE.decode | 17916.87 | 12732.65 | 5184.22 |
| B16 at 32768 | vocabulary | 221.73 | 192.87 | 28.85 |

| Prompt | Stage | Measured µs | Floor µs | Gap µs |
|---|---:|---:|---:|---:|
| 128 | MAMBA.input | 2182.07 | 269.78 | 1912.29 |
| 128 | MAMBA.mixer | 2031.64 | 13.96 | 2017.68 |
| 128 | MAMBA.output | 3927.82 | 106.58 | 3821.24 |
| 128 | ATTENTION.input | 499.93 | 34.75 | 465.18 |
| 128 | ATTENTION.mixer | 213.31 | 1.65 | 211.66 |
| 128 | ATTENTION.output | 1019.45 | 27.80 | 991.65 |
| 128 | vocabulary | 249.16 | 37.07 | 212.09 |
| 128 | MOE.expert_tp | 40167.65 | 812.66 | 39354.98 |

#### Prefill 128 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 2182.07 | 269.78 | 1912.29 |
| MAMBA.mixer | 2031.64 | 13.96 | 2017.68 |
| MAMBA.output | 3927.82 | 106.58 | 3821.24 |
| ATTENTION.input | 499.93 | 34.75 | 465.18 |
| ATTENTION.mixer | 213.31 | 1.65 | 211.66 |
| ATTENTION.output | 1019.45 | 27.80 | 991.65 |
| vocabulary | 249.16 | 37.07 | 212.09 |
| MOE.expert_tp | 40167.65 | 812.66 | 39354.98 |
| Total | 50291.03 | 1304.26 | 48986.77 |

Mean marker interval 0.897 µs.
Weight and prior-state floor 26.616 ms, 27.160 ms with repeated slice reads.
Expert workers spent 1851.9 µs on normalization and routing, 933.4 µs on scheduling, 2256.0 µs on the first wave, 31907.3 µs on remaining waves and 1632.4 µs on output.

#### Prefill 1024 starting at 3072

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 14233.49 | 2158.22 | 12075.27 |
| MAMBA.mixer | 13562.32 | 111.65 | 13450.66 |
| MAMBA.output | 20400.92 | 852.63 | 19548.29 |
| ATTENTION.input | 3596.27 | 278.03 | 3318.24 |
| ATTENTION.mixer | 11090.82 | 595.78 | 10495.04 |
| ATTENTION.output | 5358.24 | 222.43 | 5135.81 |
| vocabulary | 256.30 | 37.07 | 219.23 |
| MOE.expert_tp | 115069.95 | 6501.30 | 108568.65 |
| Total | 183568.31 | 10757.12 | 172811.19 |

Mean marker interval 0.899 µs.
Weight and prior-state floor 29.965 ms, 36.336 ms with repeated slice reads.
Expert workers spent 10599.8 µs on normalization and routing, 1302.1 µs on scheduling, 2325.1 µs on the first wave, 90047.1 µs on remaining waves and 10395.3 µs on output.

#### Writer stages at B1 after 4096

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 634.17 | 0.25 | 633.92 |
| MAMBA input | 240.00 | 625.97 | -385.97 |
| MAMBA mixer | 494.74 | 25.71 | 469.03 |
| MAMBA output | 78.98 | 247.30 | -168.32 |
| MAMBA TP and residual | 149.62 | 0.00 | 149.62 |
| ATTENTION norm and gather | 179.46 | 0.06 | 179.40 |
| ATTENTION input | 95.74 | 80.64 | 15.10 |
| ATTENTION mixer | 258.96 | 24.58 | 234.39 |
| ATTENTION output | 20.58 | 64.51 | -43.93 |
| ATTENTION TP and residual | 38.69 | 0.00 | 38.69 |
| MOE norm and gather | 447.00 | 0.24 | 446.76 |
| MOE selection | 514.68 | 61.85 | 452.83 |
| MOE expert projections | 1818.53 | 1854.72 | -36.19 |
| MOE TP and residual | 165.42 | 0.00 | 165.42 |
| head norm and gather | 15.43 | 0.01 | 15.42 |
| Vocabulary projection | 196.23 | 192.86 | 3.36 |
| Total | 5348.22 | 3178.70 | 2169.51 |

TP and residual include 18.33 µs to publish, 225.59 µs waiting, 29.55 µs to read contributions and 80.25 µs to add and store.

#### Decode B1 after 4096

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 1696.27 | 899.23 | 797.04 |
| ATTENTION.decode | 641.87 | 169.79 | 472.08 |
| MOE.decode | 2980.68 | 1916.81 | 1063.87 |
| vocabulary | 212.90 | 192.87 | 20.03 |
| Total | 5531.73 | 3178.70 | 2353.02 |

Mean marker interval 0.906 µs.

#### Writer stages at B16 after 4096

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 767.98 | 0.41 | 767.57 |
| MAMBA input | 591.62 | 625.97 | -34.35 |
| MAMBA mixer | 2510.97 | 391.41 | 2119.56 |
| MAMBA output | 78.39 | 247.30 | -168.90 |
| MAMBA TP and residual | 547.27 | 0.00 | 547.27 |
| ATTENTION norm and gather | 188.18 | 0.06 | 188.12 |
| ATTENTION input | 172.05 | 80.64 | 91.41 |
| ATTENTION mixer | 760.66 | 393.22 | 367.44 |
| ATTENTION output | 20.58 | 64.51 | -43.93 |
| ATTENTION TP and residual | 141.85 | 0.00 | 141.85 |
| MOE norm and gather | 967.66 | 0.24 | 967.42 |
| MOE selection | 679.74 | 61.85 | 617.89 |
| MOE expert projections | 16746.03 | 13466.88 | 3279.15 |
| MOE TP and residual | 485.14 | 0.00 | 485.14 |
| head norm and gather | 38.03 | 0.01 | 38.02 |
| Vocabulary projection | 177.87 | 192.86 | -15.00 |
| Total | 24874.01 | 15525.36 | 9348.65 |

TP and residual include 30.26 µs to publish, 935.90 µs waiting, 128.65 µs to read contributions and 79.45 µs to add and store.

#### Decode B16 after 4096

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 4546.79 | 1265.09 | 3281.70 |
| ATTENTION.decode | 1319.56 | 538.43 | 781.13 |
| MOE.decode | 18917.03 | 13528.97 | 5388.06 |
| vocabulary | 217.28 | 192.87 | 24.40 |
| Total | 25000.66 | 15525.36 | 9475.30 |

Mean marker interval 0.903 µs.

#### Prefill 1024 starting at 31744

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 14233.82 | 2158.22 | 12075.60 |
| MAMBA.mixer | 13566.65 | 111.65 | 13455.00 |
| MAMBA.output | 20493.21 | 852.63 | 19640.58 |
| ATTENTION.input | 3599.09 | 278.03 | 3321.06 |
| ATTENTION.mixer | 33472.17 | 5340.85 | 28131.32 |
| ATTENTION.output | 5455.87 | 222.43 | 5233.45 |
| vocabulary | 252.85 | 37.07 | 215.78 |
| MOE.expert_tp | 115111.74 | 6501.30 | 108610.44 |
| Total | 206185.41 | 15502.19 | 190683.22 |

Mean marker interval 0.901 µs.
Weight and prior-state floor 29.845 ms, 36.362 ms with repeated slice reads.
Expert workers spent 10618.7 µs on normalization and routing, 1302.2 µs on scheduling, 2328.1 µs on the first wave, 90040.4 µs on remaining waves and 10414.4 µs on output.

#### Writer stages at B1 after 32768

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 638.18 | 0.25 | 637.93 |
| MAMBA input | 238.76 | 625.97 | -387.21 |
| MAMBA mixer | 493.94 | 25.71 | 468.23 |
| MAMBA output | 78.99 | 247.30 | -168.31 |
| MAMBA TP and residual | 151.32 | 0.00 | 151.32 |
| ATTENTION norm and gather | 296.85 | 0.06 | 296.79 |
| ATTENTION input | 95.25 | 80.64 | 14.61 |
| ATTENTION mixer | 379.36 | 196.61 | 182.76 |
| ATTENTION output | 20.52 | 64.51 | -43.99 |
| ATTENTION TP and residual | 38.72 | 0.00 | 38.72 |
| MOE norm and gather | 449.62 | 0.24 | 449.38 |
| MOE selection | 515.97 | 61.85 | 454.12 |
| MOE expert projections | 1814.59 | 1854.72 | -40.13 |
| MOE TP and residual | 167.51 | 0.00 | 167.51 |
| head norm and gather | 14.81 | 0.01 | 14.80 |
| Vocabulary projection | 196.24 | 192.86 | 3.38 |
| Total | 5590.62 | 3350.74 | 2239.88 |

TP and residual include 18.36 µs to publish, 229.54 µs waiting, 29.35 µs to read contributions and 80.30 µs to add and store.

#### Decode B1 after 32768

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 1700.39 | 899.23 | 801.16 |
| ATTENTION.decode | 879.19 | 341.82 | 537.37 |
| MOE.decode | 2982.89 | 1916.81 | 1066.08 |
| vocabulary | 212.30 | 192.87 | 19.42 |
| Total | 5774.77 | 3350.74 | 2424.03 |

Mean marker interval 0.903 µs.

#### Writer stages at B16 after 32768

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 769.52 | 0.41 | 769.11 |
| MAMBA input | 591.21 | 625.97 | -34.75 |
| MAMBA mixer | 2511.98 | 391.41 | 2120.56 |
| MAMBA output | 78.41 | 247.30 | -168.89 |
| MAMBA TP and residual | 541.65 | 0.00 | 541.65 |
| ATTENTION norm and gather | 187.97 | 0.06 | 187.91 |
| ATTENTION input | 166.73 | 80.64 | 86.09 |
| ATTENTION mixer | 3911.98 | 3145.73 | 766.26 |
| ATTENTION output | 20.57 | 64.51 | -43.94 |
| ATTENTION TP and residual | 183.82 | 0.00 | 183.82 |
| MOE norm and gather | 955.58 | 0.24 | 955.33 |
| MOE selection | 678.52 | 61.85 | 616.67 |
| MOE expert projections | 15754.47 | 12670.56 | 3083.91 |
| MOE TP and residual | 489.81 | 0.00 | 489.81 |
| head norm and gather | 38.37 | 0.01 | 38.35 |
| Vocabulary projection | 182.12 | 192.86 | -10.75 |
| Total | 27062.70 | 17481.55 | 9581.15 |

TP and residual include 27.95 µs to publish, 974.91 µs waiting, 133.06 µs to read contributions and 79.36 µs to add and store.

#### Decode B16 after 32768

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 4543.17 | 1265.09 | 3278.08 |
| ATTENTION.decode | 4507.33 | 3290.94 | 1216.39 |
| MOE.decode | 17916.87 | 12732.65 | 5184.22 |
| vocabulary | 221.73 | 192.87 | 28.85 |
| Total | 27189.10 | 17481.55 | 9707.54 |

Mean marker interval 0.900 µs.
