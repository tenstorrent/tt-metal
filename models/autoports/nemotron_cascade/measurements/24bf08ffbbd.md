# Profiled physical prefix at 24bf08ffbbd

Development sweep

| Prefix | Batch | Routed experts summed over layers | Bytes per chip | DRAM ms | Step ms | Gap ms | DRAM utilization |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 1 | 138 | 1514689536 | 2.9584 | 4.3720 | 1.4137 | 67.67% |
| 4096 | 16 | 1288 | 7157396736 | 13.9793 | 18.8106 | 4.8313 | 74.32% |
| 32768 | 1 | 138 | 1602769920 | 3.1304 | 4.6724 | 1.5420 | 67.00% |
| 32768 | 16 | 1224 | 8289603840 | 16.1906 | 21.6888 | 5.4981 | 74.65% |

| Tokens | Projection | FPU s | Elapsed s | Gap s | Tokens/s | FPU utilization |
|---|---:|---:|---:|---:|---:|---:|
| 128 | single head | 0.001304 | 0.042787 | 0.041482 | 2991.59 | 3.05% |
| 4096 | single head | 0.041900 | 0.507023 | 0.465123 | 8078.52 | 8.26% |
| 32768 | single head | 0.410865 | 4.418435 | 4.007569 | 7416.20 | 9.30% |

| Tokens | Through device logits s | Readback ms | Inclusive s | Through logits FPU utilization |
|---|---:|---:|---:|---:|
| 128 | 0.039220 | 6.730 | 0.046005 | 3.33% |
| 4096 | 0.502059 | 4.964 | 0.507023 | 8.35% |
| 32768 | 4.412264 | 6.170 | 4.418435 | 9.31% |

| Restored | Suffix | FPU ms | DRAM ms | With repeat reads ms | Elapsed ms | Utilization |
|---|---:|---:|---:|---:|---:|---:|
| 4096 | 256 | 2.744 | 26.217 | 27.147 | 64.857 | 40.42% |
| 4096 | 512 | 5.461 | 26.631 | 29.124 | 92.135 | 28.90% |
| 4096 | 1024 | 10.927 | 27.001 | 33.881 | 132.729 | 20.34% |
| 32768 | 256 | 3.930 | 25.993 | 26.913 | 74.963 | 34.67% |
| 32768 | 512 | 7.833 | 26.644 | 29.139 | 107.069 | 24.89% |
| 32768 | 1024 | 15.672 | 27.035 | 34.145 | 156.813 | 17.24% |

| Decode | Stage | Measured µs | Floor µs | Gap µs |
|---|---:|---:|---:|---:|
| B1 at 4096 | MAMBA.decode | 1452.01 | 898.82 | 553.19 |
| B1 at 4096 | ATTENTION.decode | 518.67 | 169.79 | 348.88 |
| B1 at 4096 | MOE.decode | 2155.78 | 1696.90 | 458.88 |
| B1 at 4096 | vocabulary | 213.47 | 192.87 | 20.59 |
| B16 at 4096 | MAMBA.decode | 2962.39 | 1258.46 | 1703.93 |
| B16 at 4096 | ATTENTION.decode | 1228.47 | 538.43 | 690.04 |
| B16 at 4096 | MOE.decode | 14287.56 | 11989.52 | 2298.04 |
| B16 at 4096 | vocabulary | 223.77 | 192.87 | 30.89 |
| B1 at 32768 | MAMBA.decode | 1449.28 | 898.82 | 550.47 |
| B1 at 32768 | ATTENTION.decode | 804.92 | 341.82 | 463.10 |
| B1 at 32768 | MOE.decode | 2158.11 | 1696.90 | 461.21 |
| B1 at 32768 | vocabulary | 211.93 | 192.87 | 19.06 |
| B16 at 32768 | MAMBA.decode | 2964.44 | 1258.46 | 1705.98 |
| B16 at 32768 | ATTENTION.decode | 4717.85 | 3290.94 | 1426.91 |
| B16 at 32768 | MOE.decode | 13684.86 | 11448.35 | 2236.51 |
| B16 at 32768 | vocabulary | 219.98 | 192.87 | 27.11 |

| Prompt | Stage | Measured µs | Floor µs | Gap µs |
|---|---:|---:|---:|---:|
| 128 | MAMBA.input | 1738.40 | 269.78 | 1468.62 |
| 128 | MAMBA.mixer | 1361.19 | 13.96 | 1347.23 |
| 128 | MAMBA.output | 2025.78 | 106.58 | 1919.20 |
| 128 | ATTENTION.input | 342.76 | 34.75 | 308.01 |
| 128 | ATTENTION.mixer | 190.28 | 1.65 | 188.62 |
| 128 | ATTENTION.output | 513.04 | 27.80 | 485.24 |
| 128 | vocabulary | 252.52 | 37.07 | 215.44 |
| 128 | MOE.expert_tp | 32329.21 | 812.66 | 31516.55 |
| 4096 | MAMBA.input | 42561.87 | 8632.88 | 33928.99 |
| 4096 | MAMBA.mixer | 35047.54 | 446.62 | 34600.93 |
| 4096 | MAMBA.output | 47345.33 | 3410.52 | 43934.81 |
| 4096 | ATTENTION.input | 9886.67 | 1112.13 | 8774.55 |
| 4096 | ATTENTION.mixer | 34369.15 | 1366.33 | 33002.83 |
| 4096 | ATTENTION.output | 12388.78 | 889.70 | 11499.08 |
| 4096 | vocabulary | 249.29 | 37.07 | 212.22 |
| 4096 | MOE.expert_tp | 318690.15 | 26005.21 | 292684.94 |
| 32768 | MAMBA.input | 340353.10 | 69063.03 | 271290.07 |
| 32768 | MAMBA.mixer | 280372.87 | 3572.93 | 276799.95 |
| 32768 | MAMBA.output | 378754.52 | 27284.16 | 351470.36 |
| 32768 | ATTENTION.input | 79090.61 | 8897.01 | 70193.60 |
| 32768 | ATTENTION.mixer | 671728.31 | 86851.75 | 584876.57 |
| 32768 | ATTENTION.output | 99353.55 | 7117.61 | 92235.94 |
| 32768 | vocabulary | 249.96 | 37.07 | 212.88 |
| 32768 | MOE.expert_tp | 2546233.45 | 208041.72 | 2338191.74 |

| Restored Suffix | Stage | Measured µs | Floor µs | Gap µs |
|---|---:|---:|---:|---:|
| 256 at 4096 | MAMBA.input | 3010.99 | 539.55 | 2471.44 |
| 256 at 4096 | MAMBA.mixer | 2410.45 | 27.91 | 2382.54 |
| 256 at 4096 | MAMBA.output | 3744.45 | 213.16 | 3531.29 |
| 256 at 4096 | ATTENTION.input | 647.97 | 69.51 | 578.47 |
| 256 at 4096 | ATTENTION.mixer | 3217.58 | 175.42 | 3042.16 |
| 256 at 4096 | ATTENTION.output | 985.30 | 55.61 | 929.70 |
| 256 at 4096 | vocabulary | 250.20 | 37.07 | 213.13 |
| 256 at 4096 | MOE.expert_tp | 46581.76 | 1625.33 | 44956.43 |
| 512 at 4096 | MAMBA.input | 5566.42 | 1079.11 | 4487.31 |
| 512 at 4096 | MAMBA.mixer | 4529.76 | 55.83 | 4473.93 |
| 512 at 4096 | MAMBA.output | 6430.01 | 426.31 | 6003.69 |
| 512 at 4096 | ATTENTION.input | 1255.48 | 139.02 | 1116.46 |
| 512 at 4096 | ATTENTION.mixer | 6074.24 | 361.44 | 5712.79 |
| 512 at 4096 | ATTENTION.output | 1688.01 | 111.21 | 1576.80 |
| 512 at 4096 | vocabulary | 249.99 | 37.07 | 212.91 |
| 512 at 4096 | MOE.expert_tp | 61499.56 | 3250.65 | 58248.91 |
| 1024 at 4096 | MAMBA.input | 10628.05 | 2158.22 | 8469.83 |
| 1024 at 4096 | MAMBA.mixer | 8760.97 | 111.65 | 8649.31 |
| 1024 at 4096 | MAMBA.output | 11834.77 | 852.63 | 10982.14 |
| 1024 at 4096 | ATTENTION.input | 2471.04 | 278.03 | 2193.01 |
| 1024 at 4096 | ATTENTION.mixer | 11508.38 | 765.25 | 10743.13 |
| 1024 at 4096 | ATTENTION.output | 3103.38 | 222.43 | 2880.95 |
| 1024 at 4096 | vocabulary | 248.43 | 37.07 | 211.35 |
| 1024 at 4096 | MOE.expert_tp | 79497.97 | 6501.30 | 72996.66 |
| 256 at 32768 | MAMBA.input | 3018.73 | 539.55 | 2479.18 |
| 256 at 32768 | MAMBA.mixer | 2410.78 | 27.91 | 2382.87 |
| 256 at 32768 | MAMBA.output | 3734.74 | 213.16 | 3521.58 |
| 256 at 32768 | ATTENTION.input | 647.44 | 69.51 | 577.93 |
| 256 at 32768 | ATTENTION.mixer | 10259.65 | 1361.69 | 8897.95 |
| 256 at 32768 | ATTENTION.output | 975.04 | 55.61 | 919.43 |
| 256 at 32768 | vocabulary | 253.29 | 37.07 | 216.22 |
| 256 at 32768 | MOE.expert_tp | 45982.25 | 1625.33 | 44356.92 |
| 512 at 32768 | MAMBA.input | 5562.95 | 1079.11 | 4483.84 |
| 512 at 32768 | MAMBA.mixer | 4529.85 | 55.83 | 4474.02 |
| 512 at 32768 | MAMBA.output | 6428.37 | 426.31 | 6002.06 |
| 512 at 32768 | ATTENTION.input | 1256.40 | 139.02 | 1117.39 |
| 512 at 32768 | ATTENTION.mixer | 20022.68 | 2733.98 | 17288.70 |
| 512 at 32768 | ATTENTION.output | 1684.01 | 111.21 | 1572.80 |
| 512 at 32768 | vocabulary | 251.46 | 37.07 | 214.39 |
| 512 at 32768 | MOE.expert_tp | 61559.69 | 3250.65 | 58309.04 |
| 1024 at 32768 | MAMBA.input | 10634.51 | 2158.22 | 8476.29 |
| 1024 at 32768 | MAMBA.mixer | 8760.85 | 111.65 | 8649.20 |
| 1024 at 32768 | MAMBA.output | 11842.79 | 852.63 | 10990.16 |
| 1024 at 32768 | ATTENTION.input | 2471.57 | 278.03 | 2193.54 |
| 1024 at 32768 | ATTENTION.mixer | 34631.99 | 5510.32 | 29121.67 |
| 1024 at 32768 | ATTENTION.output | 3110.89 | 222.43 | 2888.47 |
| 1024 at 32768 | vocabulary | 252.68 | 37.07 | 215.61 |
| 1024 at 32768 | MOE.expert_tp | 79600.28 | 6501.30 | 73098.98 |

#### Prefill 128 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 1738.40 | 269.78 | 1468.62 |
| MAMBA.mixer | 1361.19 | 13.96 | 1347.23 |
| MAMBA.output | 2025.78 | 106.58 | 1919.20 |
| ATTENTION.input | 342.76 | 34.75 | 308.01 |
| ATTENTION.mixer | 190.28 | 1.65 | 188.62 |
| ATTENTION.output | 513.04 | 27.80 | 485.24 |
| vocabulary | 252.52 | 37.07 | 215.44 |
| MOE.expert_tp | 32329.21 | 812.66 | 31516.55 |
| Total | 38753.18 | 1304.26 | 37448.93 |

Mean marker interval 0.899 µs.
Weight and prior-state floor 23.903 ms, 24.419 ms with repeated slice reads.
Expert workers spent 1417.4 µs on normalization and routing, 928.4 µs on scheduling, 2017.9 µs on the first wave, 26129.0 µs on remaining waves and 1376.6 µs on output.

#### Prefill 1024 starting at 3072

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 10637.84 | 2158.22 | 8479.62 |
| MAMBA.mixer | 8761.31 | 111.65 | 8649.65 |
| MAMBA.output | 11838.11 | 852.63 | 10985.48 |
| ATTENTION.input | 2472.32 | 278.03 | 2194.29 |
| ATTENTION.mixer | 10707.17 | 595.78 | 10111.39 |
| ATTENTION.output | 3102.53 | 222.43 | 2880.10 |
| vocabulary | 254.97 | 37.07 | 217.90 |
| MOE.expert_tp | 79690.37 | 6501.30 | 73189.06 |
| Total | 127464.61 | 10757.12 | 116707.50 |

Mean marker interval 0.900 µs.
Weight and prior-state floor 27.106 ms, 34.086 ms with repeated slice reads.
Expert workers spent 6493.2 µs on normalization and routing, 1269.9 µs on scheduling, 1651.8 µs on the first wave, 59059.5 µs on remaining waves and 10801.8 µs on output.

#### Writer stages at B1 after 4096

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 453.67 | 0.25 | 453.41 |
| MAMBA input | 363.75 | 625.97 | -262.22 |
| MAMBA mixer | 372.87 | 25.30 | 347.57 |
| MAMBA output | 41.29 | 247.30 | -206.00 |
| MAMBA TP and residual | 126.62 | 0.00 | 126.62 |
| ATTENTION norm and gather | 133.88 | 0.06 | 133.82 |
| ATTENTION input | 54.97 | 80.64 | -25.67 |
| ATTENTION mixer | 272.41 | 24.58 | 247.83 |
| ATTENTION output | 11.21 | 64.51 | -53.31 |
| ATTENTION TP and residual | 35.50 | 0.00 | 35.50 |
| MOE norm and gather | 299.11 | 0.24 | 298.87 |
| MOE selection | 290.87 | 30.93 | 259.93 |
| MOE expert projections | 1400.46 | 1665.72 | -265.26 |
| MOE TP and residual | 132.18 | 0.00 | 132.18 |
| head norm and gather | 15.21 | 0.01 | 15.20 |
| Vocabulary projection | 197.06 | 192.86 | 4.20 |
| Total | 4201.05 | 2958.38 | 1242.67 |

TP and residual include 16.31 µs to publish, 164.40 µs waiting, 46.98 µs to read contributions and 66.61 µs to add and store.

#### Decode B1 after 4096

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 1452.01 | 898.82 | 553.19 |
| ATTENTION.decode | 518.67 | 169.79 | 348.88 |
| MOE.decode | 2155.78 | 1696.90 | 458.88 |
| vocabulary | 213.47 | 192.87 | 20.59 |
| Total | 4339.92 | 2958.38 | 1381.55 |

Mean marker interval 0.905 µs.

#### Writer stages at B16 after 4096

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 721.50 | 0.41 | 721.09 |
| MAMBA input | 497.10 | 625.97 | -128.87 |
| MAMBA mixer | 1326.02 | 384.79 | 941.23 |
| MAMBA output | 41.42 | 247.30 | -205.88 |
| MAMBA TP and residual | 329.10 | 0.00 | 329.10 |
| ATTENTION norm and gather | 119.44 | 0.06 | 119.38 |
| ATTENTION input | 170.44 | 80.64 | 89.80 |
| ATTENTION mixer | 816.92 | 393.22 | 423.70 |
| ATTENTION output | 11.12 | 64.51 | -53.40 |
| ATTENTION TP and residual | 85.72 | 0.00 | 85.72 |
| MOE norm and gather | 509.46 | 0.24 | 509.22 |
| MOE selection | 586.39 | 30.93 | 555.46 |
| MOE expert projections | 12813.53 | 11958.34 | 855.18 |
| MOE TP and residual | 341.70 | 0.00 | 341.70 |
| head norm and gather | 38.59 | 0.01 | 38.58 |
| Vocabulary projection | 183.88 | 192.86 | -8.98 |
| Total | 18592.34 | 13979.29 | 4613.05 |

TP and residual include 21.46 µs to publish, 570.07 µs waiting, 96.87 µs to read contributions and 68.13 µs to add and store.

#### Decode B16 after 4096

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 2962.39 | 1258.46 | 1703.93 |
| ATTENTION.decode | 1228.47 | 538.43 | 690.04 |
| MOE.decode | 14287.56 | 11989.52 | 2298.04 |
| vocabulary | 223.77 | 192.87 | 30.89 |
| Total | 18702.19 | 13979.29 | 4722.90 |

Mean marker interval 0.901 µs.

#### Prefill 256 starting at 4096

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 3010.99 | 539.55 | 2471.44 |
| MAMBA.mixer | 2410.45 | 27.91 | 2382.54 |
| MAMBA.output | 3744.45 | 213.16 | 3531.29 |
| ATTENTION.input | 647.97 | 69.51 | 578.47 |
| ATTENTION.mixer | 3217.58 | 175.42 | 3042.16 |
| ATTENTION.output | 985.30 | 55.61 | 929.70 |
| vocabulary | 250.20 | 37.07 | 213.13 |
| MOE.expert_tp | 46581.76 | 1625.33 | 44956.43 |
| Total | 60848.70 | 2743.56 | 58105.14 |

Mean marker interval 0.900 µs.
Weight and prior-state floor 26.214 ms, 27.144 ms with repeated slice reads.
Expert workers spent 2527.4 µs on normalization and routing, 847.6 µs on scheduling, 2006.9 µs on the first wave, 38063.8 µs on remaining waves and 2825.8 µs on output.

#### Prefill 512 starting at 4096

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 5566.42 | 1079.11 | 4487.31 |
| MAMBA.mixer | 4529.76 | 55.83 | 4473.93 |
| MAMBA.output | 6430.01 | 426.31 | 6003.69 |
| ATTENTION.input | 1255.48 | 139.02 | 1116.46 |
| ATTENTION.mixer | 6074.24 | 361.44 | 5712.79 |
| ATTENTION.output | 1688.01 | 111.21 | 1576.80 |
| vocabulary | 249.99 | 37.07 | 212.91 |
| MOE.expert_tp | 61499.56 | 3250.65 | 58248.91 |
| Total | 87293.46 | 5460.64 | 81832.81 |

Mean marker interval 0.900 µs.
Weight and prior-state floor 26.625 ms, 29.118 ms with repeated slice reads.
Expert workers spent 4653.8 µs on normalization and routing, 979.8 µs on scheduling, 1852.2 µs on the first wave, 48299.7 µs on remaining waves and 5445.9 µs on output.

#### Prefill 1024 starting at 4096

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 10628.05 | 2158.22 | 8469.83 |
| MAMBA.mixer | 8760.97 | 111.65 | 8649.31 |
| MAMBA.output | 11834.77 | 852.63 | 10982.14 |
| ATTENTION.input | 2471.04 | 278.03 | 2193.01 |
| ATTENTION.mixer | 11508.38 | 765.25 | 10743.13 |
| ATTENTION.output | 3103.38 | 222.43 | 2880.95 |
| vocabulary | 248.43 | 37.07 | 211.35 |
| MOE.expert_tp | 79497.97 | 6501.30 | 72996.66 |
| Total | 128052.98 | 10926.58 | 117126.39 |

Mean marker interval 0.897 µs.
Weight and prior-state floor 26.991 ms, 33.871 ms with repeated slice reads.
Expert workers spent 6484.3 µs on normalization and routing, 1269.8 µs on scheduling, 1675.6 µs on the first wave, 58816.0 µs on remaining waves and 10827.9 µs on output.

#### Prefill 1024 starting at 31744

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 10634.27 | 2158.22 | 8476.05 |
| MAMBA.mixer | 8763.37 | 111.65 | 8651.72 |
| MAMBA.output | 11830.84 | 852.63 | 10978.21 |
| ATTENTION.input | 2472.39 | 278.03 | 2194.36 |
| ATTENTION.mixer | 34437.55 | 5340.85 | 29096.69 |
| ATTENTION.output | 3103.15 | 222.43 | 2880.72 |
| vocabulary | 251.92 | 37.07 | 214.85 |
| MOE.expert_tp | 79419.59 | 6501.30 | 72918.29 |
| Total | 150913.09 | 15502.19 | 135410.90 |

Mean marker interval 0.900 µs.
Weight and prior-state floor 26.982 ms, 33.981 ms with repeated slice reads.
Expert workers spent 6496.6 µs on normalization and routing, 1270.0 µs on scheduling, 1701.4 µs on the first wave, 58733.2 µs on remaining waves and 10822.4 µs on output.

#### Writer stages at B1 after 32768

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 449.88 | 0.25 | 449.63 |
| MAMBA input | 366.47 | 625.97 | -259.50 |
| MAMBA mixer | 373.03 | 25.30 | 347.73 |
| MAMBA output | 41.28 | 247.30 | -206.01 |
| MAMBA TP and residual | 125.07 | 0.00 | 125.07 |
| ATTENTION norm and gather | 229.62 | 0.06 | 229.56 |
| ATTENTION input | 55.55 | 80.64 | -25.09 |
| ATTENTION mixer | 458.21 | 196.61 | 261.60 |
| ATTENTION output | 11.18 | 64.51 | -53.34 |
| ATTENTION TP and residual | 39.54 | 0.00 | 39.54 |
| MOE norm and gather | 299.09 | 0.24 | 298.85 |
| MOE selection | 292.67 | 30.93 | 261.74 |
| MOE expert projections | 1403.13 | 1665.72 | -262.59 |
| MOE TP and residual | 130.04 | 0.00 | 130.04 |
| head norm and gather | 15.23 | 0.01 | 15.22 |
| Vocabulary projection | 195.52 | 192.86 | 2.65 |
| Total | 4485.53 | 3130.41 | 1355.12 |

TP and residual include 16.36 µs to publish, 164.05 µs waiting, 47.41 µs to read contributions and 66.84 µs to add and store.

#### Decode B1 after 32768

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 1449.28 | 898.82 | 550.47 |
| ATTENTION.decode | 804.92 | 341.82 | 463.10 |
| MOE.decode | 2158.11 | 1696.90 | 461.21 |
| vocabulary | 211.93 | 192.87 | 19.06 |
| Total | 4624.25 | 3130.41 | 1493.84 |

Mean marker interval 0.906 µs.

#### Writer stages at B16 after 32768

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 721.55 | 0.41 | 721.14 |
| MAMBA input | 497.60 | 625.97 | -128.37 |
| MAMBA mixer | 1327.53 | 384.79 | 942.74 |
| MAMBA output | 41.43 | 247.30 | -205.87 |
| MAMBA TP and residual | 329.21 | 0.00 | 329.21 |
| ATTENTION norm and gather | 119.14 | 0.06 | 119.08 |
| ATTENTION input | 136.26 | 80.64 | 55.62 |
| ATTENTION mixer | 4223.93 | 3145.73 | 1078.20 |
| ATTENTION output | 11.13 | 64.51 | -53.39 |
| ATTENTION TP and residual | 202.47 | 0.00 | 202.47 |
| MOE norm and gather | 511.49 | 0.24 | 511.25 |
| MOE selection | 580.71 | 30.93 | 549.78 |
| MOE expert projections | 12229.18 | 11417.17 | 812.01 |
| MOE TP and residual | 327.19 | 0.00 | 327.19 |
| head norm and gather | 41.91 | 0.01 | 41.90 |
| Vocabulary projection | 176.80 | 192.86 | -16.06 |
| Total | 21477.53 | 16190.63 | 5286.90 |

TP and residual include 21.34 µs to publish, 672.59 µs waiting, 96.80 µs to read contributions and 68.14 µs to add and store.

#### Decode B16 after 32768

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 2964.44 | 1258.46 | 1705.98 |
| ATTENTION.decode | 4717.85 | 3290.94 | 1426.91 |
| MOE.decode | 13684.86 | 11448.35 | 2236.51 |
| vocabulary | 219.98 | 192.87 | 27.11 |
| Total | 21587.14 | 16190.63 | 5396.50 |

Mean marker interval 0.900 µs.

#### Prefill 256 starting at 32768

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 3018.73 | 539.55 | 2479.18 |
| MAMBA.mixer | 2410.78 | 27.91 | 2382.87 |
| MAMBA.output | 3734.74 | 213.16 | 3521.58 |
| ATTENTION.input | 647.44 | 69.51 | 577.93 |
| ATTENTION.mixer | 10259.65 | 1361.69 | 8897.95 |
| ATTENTION.output | 975.04 | 55.61 | 919.43 |
| vocabulary | 253.29 | 37.07 | 216.22 |
| MOE.expert_tp | 45982.25 | 1625.33 | 44356.92 |
| Total | 67281.91 | 3929.83 | 63352.08 |

Mean marker interval 0.900 µs.
Weight and prior-state floor 25.991 ms, 26.911 ms with repeated slice reads.
Expert workers spent 2531.1 µs on normalization and routing, 847.6 µs on scheduling, 1999.3 µs on the first wave, 37491.8 µs on remaining waves and 2781.2 µs on output.

#### Prefill 512 starting at 32768

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 5562.95 | 1079.11 | 4483.84 |
| MAMBA.mixer | 4529.85 | 55.83 | 4474.02 |
| MAMBA.output | 6428.37 | 426.31 | 6002.06 |
| ATTENTION.input | 1256.40 | 139.02 | 1117.39 |
| ATTENTION.mixer | 20022.68 | 2733.98 | 17288.70 |
| ATTENTION.output | 1684.01 | 111.21 | 1572.80 |
| vocabulary | 251.46 | 37.07 | 214.39 |
| MOE.expert_tp | 61559.69 | 3250.65 | 58309.04 |
| Total | 101295.42 | 7833.18 | 93462.24 |

Mean marker interval 0.899 µs.
Weight and prior-state floor 26.639 ms, 29.133 ms with repeated slice reads.
Expert workers spent 4671.7 µs on normalization and routing, 979.8 µs on scheduling, 1847.2 µs on the first wave, 48340.0 µs on remaining waves and 5437.8 µs on output.

#### Prefill 1024 starting at 32768

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 10634.51 | 2158.22 | 8476.29 |
| MAMBA.mixer | 8760.85 | 111.65 | 8649.20 |
| MAMBA.output | 11842.79 | 852.63 | 10990.16 |
| ATTENTION.input | 2471.57 | 278.03 | 2193.54 |
| ATTENTION.mixer | 34631.99 | 5510.32 | 29121.67 |
| ATTENTION.output | 3110.89 | 222.43 | 2888.47 |
| vocabulary | 252.68 | 37.07 | 215.61 |
| MOE.expert_tp | 79600.28 | 6501.30 | 73098.98 |
| Total | 151305.57 | 15671.65 | 135633.92 |

Mean marker interval 0.900 µs.
Weight and prior-state floor 27.024 ms, 34.135 ms with repeated slice reads.
Expert workers spent 6473.6 µs on normalization and routing, 1270.8 µs on scheduling, 1687.1 µs on the first wave, 58941.3 µs on remaining waves and 10845.5 µs on output.

#### Prefill 4096 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 42561.87 | 8632.88 | 33928.99 |
| MAMBA.mixer | 35047.54 | 446.62 | 34600.93 |
| MAMBA.output | 47345.33 | 3410.52 | 43934.81 |
| ATTENTION.input | 9886.67 | 1112.13 | 8774.55 |
| ATTENTION.mixer | 34369.15 | 1366.33 | 33002.83 |
| ATTENTION.output | 12388.78 | 889.70 | 11499.08 |
| vocabulary | 249.29 | 37.07 | 212.22 |
| MOE.expert_tp | 318690.15 | 26005.21 | 292684.94 |
| Total | 500538.80 | 41900.45 | 458638.35 |

Mean marker interval 0.899 µs.

#### Prefill 32768 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 340353.10 | 69063.03 | 271290.07 |
| MAMBA.mixer | 280372.87 | 3572.93 | 276799.95 |
| MAMBA.output | 378754.52 | 27284.16 | 351470.36 |
| ATTENTION.input | 79090.61 | 8897.01 | 70193.60 |
| ATTENTION.mixer | 671728.31 | 86851.75 | 584876.57 |
| ATTENTION.output | 99353.55 | 7117.61 | 92235.94 |
| vocabulary | 249.96 | 37.07 | 212.88 |
| MOE.expert_tp | 2546233.45 | 208041.72 | 2338191.74 |
| Total | 4396136.37 | 410865.26 | 3985271.10 |

Mean marker interval 0.900 µs.
