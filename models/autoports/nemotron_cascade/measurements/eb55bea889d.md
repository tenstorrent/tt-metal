# Physical prefixes on 20261227-001804-eb55bea889d

Additional development profile after sizing the optional timestamp record. The five 128-token prompts use the seeds from the earlier c6f141e3fee HTTP run. Serving results for the final build are checked against its own revision.

Development sweep

| Prefix | Batch | Routed experts summed over layers | Bytes per chip | DRAM ms | Step ms | Gap ms | DRAM utilization |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 1 | 138 | 1514689536 | 2.9584 | 4.2821 | 1.3237 | 69.09% |
| 4096 | 16 | 1288 | 7157396736 | 13.9793 | 18.5732 | 4.5939 | 75.27% |
| 32768 | 1 | 138 | 1602769920 | 3.1304 | 4.5515 | 1.4211 | 68.78% |
| 32768 | 16 | 1224 | 8289603840 | 16.1906 | 21.3570 | 5.1664 | 75.81% |

| Tokens | Projection | FPU s | Elapsed s | Gap s | Tokens/s | FPU utilization |
|---|---:|---:|---:|---:|---:|---:|
| 128 | single head | 0.001304 | 0.041230 | 0.039926 | 3104.55 | 3.16% |
| 4096 | single head | 0.041900 | 0.450851 | 0.408951 | 9085.04 | 9.29% |
| 32768 | single head | 0.410865 | 3.952397 | 3.541532 | 8290.66 | 10.40% |

| Tokens | Through device logits s | Readback ms | Inclusive s | Through logits FPU utilization |
|---|---:|---:|---:|---:|
| 128 | 0.037860 | 3.470 | 0.041341 | 3.44% |
| 4096 | 0.446911 | 3.940 | 0.450851 | 9.38% |
| 32768 | 3.941517 | 10.880 | 3.952397 | 10.42% |

| Restored | Suffix | FPU ms | DRAM ms | With repeat reads ms | Elapsed ms | Utilization |
|---|---:|---:|---:|---:|---:|---:|
| 4096 | 256 | 2.744 | 26.217 | 27.147 | 55.759 | 47.02% |
| 4096 | 512 | 5.461 | 26.631 | 29.124 | 76.042 | 35.02% |
| 4096 | 1024 | 10.927 | 27.001 | 33.881 | 118.523 | 22.78% |
| 32768 | 256 | 3.930 | 25.993 | 26.913 | 61.673 | 42.15% |
| 32768 | 512 | 7.833 | 26.644 | 29.139 | 89.144 | 29.89% |
| 32768 | 1024 | 15.672 | 27.035 | 34.145 | 140.372 | 19.26% |

| Decode | Stage | Measured µs | Floor µs | Gap µs |
|---|---:|---:|---:|---:|
| B1 at 4096 | MAMBA.decode | 1451.78 | 898.82 | 552.96 |
| B1 at 4096 | ATTENTION.decode | 442.73 | 169.79 | 272.94 |
| B1 at 4096 | MOE.decode | 2134.03 | 1696.90 | 437.13 |
| B1 at 4096 | vocabulary | 212.69 | 192.87 | 19.82 |
| B16 at 4096 | MAMBA.decode | 2979.90 | 1258.46 | 1721.43 |
| B16 at 4096 | ATTENTION.decode | 1176.24 | 538.43 | 637.81 |
| B16 at 4096 | MOE.decode | 14094.09 | 11989.52 | 2104.57 |
| B16 at 4096 | vocabulary | 222.14 | 192.87 | 29.26 |
| B1 at 32768 | MAMBA.decode | 1453.28 | 898.82 | 554.47 |
| B1 at 32768 | ATTENTION.decode | 715.12 | 341.82 | 373.29 |
| B1 at 32768 | MOE.decode | 2129.99 | 1696.90 | 433.09 |
| B1 at 32768 | vocabulary | 211.79 | 192.87 | 18.92 |
| B16 at 32768 | MAMBA.decode | 2963.12 | 1258.46 | 1704.65 |
| B16 at 32768 | ATTENTION.decode | 4511.64 | 3290.94 | 1220.70 |
| B16 at 32768 | MOE.decode | 13492.47 | 11448.35 | 2044.12 |
| B16 at 32768 | vocabulary | 220.25 | 192.87 | 27.38 |

| Prompt | Stage | Measured µs | Floor µs | Gap µs |
|---|---:|---:|---:|---:|
| 128 | MAMBA.input | 1447.49 | 269.78 | 1177.72 |
| 128 | MAMBA.mixer | 1328.27 | 13.96 | 1314.31 |
| 128 | MAMBA.output | 1907.61 | 106.58 | 1801.03 |
| 128 | ATTENTION.input | 306.83 | 34.75 | 272.08 |
| 128 | ATTENTION.mixer | 189.86 | 1.65 | 188.20 |
| 128 | ATTENTION.output | 465.06 | 27.80 | 437.25 |
| 128 | vocabulary | 244.89 | 37.07 | 207.82 |
| 128 | MOE.expert_tp | 31664.55 | 812.66 | 30851.89 |
| 4096 | MAMBA.input | 35344.03 | 8632.88 | 26711.15 |
| 4096 | MAMBA.mixer | 34043.59 | 446.62 | 33596.98 |
| 4096 | MAMBA.output | 35742.96 | 3410.52 | 32332.44 |
| 4096 | ATTENTION.input | 8371.39 | 1112.13 | 7259.26 |
| 4096 | ATTENTION.mixer | 33578.83 | 1366.33 | 32212.50 |
| 4096 | ATTENTION.output | 9286.14 | 889.70 | 8396.44 |
| 4096 | vocabulary | 249.65 | 37.07 | 212.58 |
| 4096 | MOE.expert_tp | 287727.75 | 26005.21 | 261722.53 |
| 32768 | MAMBA.input | 282690.52 | 69063.03 | 213627.49 |
| 32768 | MAMBA.mixer | 272350.43 | 3572.93 | 268777.50 |
| 32768 | MAMBA.output | 285717.94 | 27284.16 | 258433.78 |
| 32768 | ATTENTION.input | 66961.06 | 8897.01 | 58064.06 |
| 32768 | ATTENTION.mixer | 634777.51 | 86851.75 | 547925.76 |
| 32768 | ATTENTION.output | 77850.53 | 7117.61 | 70732.92 |
| 32768 | vocabulary | 247.64 | 37.07 | 210.57 |
| 32768 | MOE.expert_tp | 2297849.73 | 208041.72 | 2089808.01 |

| Restored Suffix | Stage | Measured µs | Floor µs | Gap µs |
|---|---:|---:|---:|---:|
| 256 at 4096 | MAMBA.input | 2514.23 | 539.55 | 1974.68 |
| 256 at 4096 | MAMBA.mixer | 2355.32 | 27.91 | 2327.40 |
| 256 at 4096 | MAMBA.output | 3079.97 | 213.16 | 2866.81 |
| 256 at 4096 | ATTENTION.input | 560.22 | 69.51 | 490.71 |
| 256 at 4096 | ATTENTION.mixer | 3131.62 | 175.42 | 2956.20 |
| 256 at 4096 | ATTENTION.output | 806.93 | 55.61 | 751.33 |
| 256 at 4096 | vocabulary | 250.99 | 37.07 | 213.92 |
| 256 at 4096 | MOE.expert_tp | 38700.27 | 1625.33 | 37074.94 |
| 512 at 4096 | MAMBA.input | 4622.05 | 1079.11 | 3542.94 |
| 512 at 4096 | MAMBA.mixer | 4409.23 | 55.83 | 4353.40 |
| 512 at 4096 | MAMBA.output | 5030.70 | 426.31 | 4604.39 |
| 512 at 4096 | ATTENTION.input | 1071.04 | 139.02 | 932.03 |
| 512 at 4096 | ATTENTION.mixer | 5903.46 | 361.44 | 5542.02 |
| 512 at 4096 | ATTENTION.output | 1318.74 | 111.21 | 1207.53 |
| 512 at 4096 | vocabulary | 253.06 | 37.07 | 215.99 |
| 512 at 4096 | MOE.expert_tp | 49064.71 | 3250.65 | 45814.06 |
| 1024 at 4096 | MAMBA.input | 8824.79 | 2158.22 | 6666.57 |
| 1024 at 4096 | MAMBA.mixer | 8509.16 | 111.65 | 8397.50 |
| 1024 at 4096 | MAMBA.output | 8918.32 | 852.63 | 8065.69 |
| 1024 at 4096 | ATTENTION.input | 2091.87 | 278.03 | 1813.84 |
| 1024 at 4096 | ATTENTION.mixer | 11157.06 | 765.25 | 10391.81 |
| 1024 at 4096 | ATTENTION.output | 2351.24 | 222.43 | 2128.82 |
| 1024 at 4096 | vocabulary | 246.74 | 37.07 | 209.67 |
| 1024 at 4096 | MOE.expert_tp | 71770.78 | 6501.30 | 65269.48 |
| 256 at 32768 | MAMBA.input | 2508.98 | 539.55 | 1969.42 |
| 256 at 32768 | MAMBA.mixer | 2355.41 | 27.91 | 2327.50 |
| 256 at 32768 | MAMBA.output | 3080.66 | 213.16 | 2867.50 |
| 256 at 32768 | ATTENTION.input | 560.90 | 69.51 | 491.39 |
| 256 at 32768 | ATTENTION.mixer | 9645.54 | 1361.69 | 8283.85 |
| 256 at 32768 | ATTENTION.output | 869.89 | 55.61 | 814.28 |
| 256 at 32768 | vocabulary | 249.30 | 37.07 | 212.23 |
| 256 at 32768 | MOE.expert_tp | 38189.69 | 1625.33 | 36564.37 |
| 512 at 32768 | MAMBA.input | 4605.70 | 1079.11 | 3526.59 |
| 512 at 32768 | MAMBA.mixer | 4409.11 | 55.83 | 4353.28 |
| 512 at 32768 | MAMBA.output | 5015.98 | 426.31 | 4589.66 |
| 512 at 32768 | ATTENTION.input | 1071.97 | 139.02 | 932.96 |
| 512 at 32768 | ATTENTION.mixer | 18796.04 | 2733.98 | 16062.06 |
| 512 at 32768 | ATTENTION.output | 1459.36 | 111.21 | 1348.14 |
| 512 at 32768 | vocabulary | 248.78 | 37.07 | 211.71 |
| 512 at 32768 | MOE.expert_tp | 48933.19 | 3250.65 | 45682.54 |
| 1024 at 32768 | MAMBA.input | 8833.71 | 2158.22 | 6675.49 |
| 1024 at 32768 | MAMBA.mixer | 8510.58 | 111.65 | 8398.92 |
| 1024 at 32768 | MAMBA.output | 8940.52 | 852.63 | 8087.89 |
| 1024 at 32768 | ATTENTION.input | 2092.83 | 278.03 | 1814.80 |
| 1024 at 32768 | ATTENTION.mixer | 32281.13 | 5510.32 | 26770.81 |
| 1024 at 32768 | ATTENTION.output | 2567.06 | 222.43 | 2344.63 |
| 1024 at 32768 | vocabulary | 249.57 | 37.07 | 212.50 |
| 1024 at 32768 | MOE.expert_tp | 71710.73 | 6501.30 | 65209.43 |

#### Prefill 128 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 1447.49 | 269.78 | 1177.72 |
| MAMBA.mixer | 1328.27 | 13.96 | 1314.31 |
| MAMBA.output | 1907.61 | 106.58 | 1801.03 |
| ATTENTION.input | 306.83 | 34.75 | 272.08 |
| ATTENTION.mixer | 189.86 | 1.65 | 188.20 |
| ATTENTION.output | 465.06 | 27.80 | 437.25 |
| vocabulary | 244.89 | 37.07 | 207.82 |
| MOE.expert_tp | 31664.55 | 812.66 | 30851.89 |
| Total | 37554.56 | 1304.26 | 36250.30 |

Mean marker interval 0.900 µs.
Weight and prior-state floor 23.903 ms, 24.419 ms with repeated slice reads.
Expert workers spent 1270.7 µs on normalization and routing, 931.2 µs on scheduling, 2051.4 µs on the first wave, 25863.0 µs on remaining waves and 1116.9 µs on output.

#### Prefill 128 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 1450.16 | 269.78 | 1180.39 |
| MAMBA.mixer | 1326.25 | 13.96 | 1312.29 |
| MAMBA.output | 1906.39 | 106.58 | 1799.81 |
| ATTENTION.input | 306.79 | 34.75 | 272.04 |
| ATTENTION.mixer | 189.78 | 1.65 | 188.12 |
| ATTENTION.output | 463.18 | 27.80 | 435.38 |
| vocabulary | 250.79 | 37.07 | 213.72 |
| MOE.expert_tp | 29712.59 | 812.66 | 28899.93 |
| Total | 35605.94 | 1304.26 | 34301.68 |

Mean marker interval 0.899 µs.
Weight and prior-state floor 20.798 ms, 22.040 ms with repeated slice reads.
Expert workers spent 1273.6 µs on normalization and routing, 996.7 µs on scheduling, 1905.9 µs on the first wave, 24074.7 µs on remaining waves and 1041.6 µs on output.

#### Prefill 128 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 1450.77 | 269.78 | 1181.00 |
| MAMBA.mixer | 1327.73 | 13.96 | 1313.78 |
| MAMBA.output | 1892.01 | 106.58 | 1785.43 |
| ATTENTION.input | 306.77 | 34.75 | 272.01 |
| ATTENTION.mixer | 189.58 | 1.65 | 187.92 |
| ATTENTION.output | 464.88 | 27.80 | 437.08 |
| vocabulary | 250.00 | 37.07 | 212.93 |
| MOE.expert_tp | 29186.91 | 812.66 | 28374.25 |
| Total | 35068.66 | 1304.26 | 33764.40 |

Mean marker interval 0.900 µs.
Weight and prior-state floor 19.938 ms, 21.386 ms with repeated slice reads.
Expert workers spent 1273.6 µs on normalization and routing, 990.6 µs on scheduling, 2003.4 µs on the first wave, 23451.5 µs on remaining waves and 1076.7 µs on output.

#### Prefill 128 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 1448.96 | 269.78 | 1179.18 |
| MAMBA.mixer | 1326.95 | 13.96 | 1312.99 |
| MAMBA.output | 1874.09 | 106.58 | 1767.52 |
| ATTENTION.input | 306.44 | 34.75 | 271.68 |
| ATTENTION.mixer | 189.84 | 1.65 | 188.18 |
| ATTENTION.output | 464.46 | 27.80 | 436.66 |
| vocabulary | 249.95 | 37.07 | 212.88 |
| MOE.expert_tp | 29479.23 | 812.66 | 28666.57 |
| Total | 35339.93 | 1304.26 | 34035.67 |

Mean marker interval 0.901 µs.
Weight and prior-state floor 20.506 ms, 21.810 ms with repeated slice reads.
Expert workers spent 1273.8 µs on normalization and routing, 994.8 µs on scheduling, 1987.6 µs on the first wave, 23692.5 µs on remaining waves and 1027.9 µs on output.

#### Prefill 128 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 1451.45 | 269.78 | 1181.67 |
| MAMBA.mixer | 1327.21 | 13.96 | 1313.25 |
| MAMBA.output | 1885.32 | 106.58 | 1778.75 |
| ATTENTION.input | 304.54 | 34.75 | 269.78 |
| ATTENTION.mixer | 190.04 | 1.65 | 188.39 |
| ATTENTION.output | 463.18 | 27.80 | 435.38 |
| vocabulary | 249.34 | 37.07 | 212.27 |
| MOE.expert_tp | 29029.91 | 812.66 | 28217.24 |
| Total | 34900.99 | 1304.26 | 33596.73 |

Mean marker interval 0.901 µs.
Weight and prior-state floor 19.892 ms, 21.289 ms with repeated slice reads.
Expert workers spent 1278.5 µs on normalization and routing, 1000.7 µs on scheduling, 1932.2 µs on the first wave, 23335.2 µs on remaining waves and 1074.5 µs on output.

#### Prefill 128 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 1449.22 | 269.78 | 1179.44 |
| MAMBA.mixer | 1327.33 | 13.96 | 1313.37 |
| MAMBA.output | 1876.87 | 106.58 | 1770.29 |
| ATTENTION.input | 304.47 | 34.75 | 269.72 |
| ATTENTION.mixer | 189.55 | 1.65 | 187.89 |
| ATTENTION.output | 464.18 | 27.80 | 436.37 |
| vocabulary | 249.83 | 37.07 | 212.76 |
| MOE.expert_tp | 29197.93 | 812.66 | 28385.27 |
| Total | 35059.37 | 1304.26 | 33755.12 |

Mean marker interval 0.900 µs.
Weight and prior-state floor 20.234 ms, 21.559 ms with repeated slice reads.
Expert workers spent 1273.0 µs on normalization and routing, 991.6 µs on scheduling, 1941.3 µs on the first wave, 23481.3 µs on remaining waves and 1130.5 µs on output.

#### Prefill 1024 starting at 3072

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 8836.53 | 2158.22 | 6678.31 |
| MAMBA.mixer | 8512.28 | 111.65 | 8400.62 |
| MAMBA.output | 8909.40 | 852.63 | 8056.77 |
| ATTENTION.input | 2093.30 | 278.03 | 1815.26 |
| ATTENTION.mixer | 10404.13 | 595.78 | 9808.35 |
| ATTENTION.output | 2333.65 | 222.43 | 2111.22 |
| vocabulary | 251.79 | 37.07 | 214.72 |
| MOE.expert_tp | 71774.98 | 6501.30 | 65273.68 |
| Total | 113116.07 | 10757.12 | 102358.95 |

Mean marker interval 0.900 µs.
Weight and prior-state floor 27.106 ms, 34.086 ms with repeated slice reads.
Expert workers spent 5776.2 µs on normalization and routing, 1288.5 µs on scheduling, 1700.8 µs on the first wave, 54881.1 µs on remaining waves and 7755.2 µs on output.

#### Writer stages at B1 after 4096

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 448.81 | 0.25 | 448.56 |
| MAMBA input | 366.25 | 625.97 | -259.72 |
| MAMBA mixer | 374.41 | 25.30 | 349.11 |
| MAMBA output | 41.19 | 247.30 | -206.11 |
| MAMBA TP and residual | 127.39 | 0.00 | 127.39 |
| ATTENTION norm and gather | 136.40 | 0.06 | 136.33 |
| ATTENTION input | 55.51 | 80.64 | -25.13 |
| ATTENTION mixer | 190.67 | 24.58 | 166.09 |
| ATTENTION output | 11.13 | 64.51 | -53.39 |
| ATTENTION TP and residual | 38.38 | 0.00 | 38.38 |
| MOE norm and gather | 297.47 | 0.24 | 297.23 |
| MOE selection | 245.48 | 30.93 | 214.55 |
| MOE expert projections | 1413.73 | 1665.72 | -251.99 |
| MOE TP and residual | 142.93 | 0.00 | 142.93 |
| head norm and gather | 15.31 | 0.01 | 15.30 |
| Vocabulary projection | 196.09 | 192.86 | 3.22 |
| Total | 4101.13 | 2958.38 | 1142.75 |

TP and residual include 16.57 µs to publish, 175.85 µs waiting, 49.05 µs to read contributions and 67.22 µs to add and store.

#### Decode B1 after 4096

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 1451.78 | 898.82 | 552.96 |
| ATTENTION.decode | 442.73 | 169.79 | 272.94 |
| MOE.decode | 2134.03 | 1696.90 | 437.13 |
| vocabulary | 212.69 | 192.87 | 19.82 |
| Total | 4241.23 | 2958.38 | 1282.85 |

Mean marker interval 0.903 µs.

#### Writer stages at B16 after 4096

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 723.79 | 0.41 | 723.38 |
| MAMBA input | 494.25 | 625.97 | -131.71 |
| MAMBA mixer | 1332.32 | 384.79 | 947.53 |
| MAMBA output | 41.38 | 247.30 | -205.92 |
| MAMBA TP and residual | 340.80 | 0.00 | 340.80 |
| ATTENTION norm and gather | 119.38 | 0.06 | 119.32 |
| ATTENTION input | 171.55 | 80.64 | 90.91 |
| ATTENTION mixer | 764.90 | 393.22 | 371.68 |
| ATTENTION output | 11.04 | 64.51 | -53.47 |
| ATTENTION TP and residual | 84.27 | 0.00 | 84.27 |
| MOE norm and gather | 507.24 | 0.24 | 507.00 |
| MOE selection | 402.46 | 30.93 | 371.53 |
| MOE expert projections | 12816.76 | 11958.34 | 858.42 |
| MOE TP and residual | 331.26 | 0.00 | 331.26 |
| head norm and gather | 40.36 | 0.01 | 40.35 |
| Vocabulary projection | 180.54 | 192.86 | -12.32 |
| Total | 18362.31 | 13979.29 | 4383.02 |

TP and residual include 21.40 µs to publish, 570.55 µs waiting, 96.39 µs to read contributions and 67.97 µs to add and store.

#### Decode B16 after 4096

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 2979.90 | 1258.46 | 1721.43 |
| ATTENTION.decode | 1176.24 | 538.43 | 637.81 |
| MOE.decode | 14094.09 | 11989.52 | 2104.57 |
| vocabulary | 222.14 | 192.87 | 29.26 |
| Total | 18472.37 | 13979.29 | 4493.08 |

Mean marker interval 0.902 µs.

#### Prefill 256 starting at 4096

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 2514.23 | 539.55 | 1974.68 |
| MAMBA.mixer | 2355.32 | 27.91 | 2327.40 |
| MAMBA.output | 3079.97 | 213.16 | 2866.81 |
| ATTENTION.input | 560.22 | 69.51 | 490.71 |
| ATTENTION.mixer | 3131.62 | 175.42 | 2956.20 |
| ATTENTION.output | 806.93 | 55.61 | 751.33 |
| vocabulary | 250.99 | 37.07 | 213.92 |
| MOE.expert_tp | 38700.27 | 1625.33 | 37074.94 |
| Total | 51399.55 | 2743.56 | 48655.99 |

Mean marker interval 0.902 µs.
Weight and prior-state floor 26.214 ms, 27.144 ms with repeated slice reads.
Expert workers spent 2206.4 µs on normalization and routing, 814.7 µs on scheduling, 1900.8 µs on the first wave, 31542.5 µs on remaining waves and 1903.6 µs on output.

#### Prefill 512 starting at 4096

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 4622.05 | 1079.11 | 3542.94 |
| MAMBA.mixer | 4409.23 | 55.83 | 4353.40 |
| MAMBA.output | 5030.70 | 426.31 | 4604.39 |
| ATTENTION.input | 1071.04 | 139.02 | 932.03 |
| ATTENTION.mixer | 5903.46 | 361.44 | 5542.02 |
| ATTENTION.output | 1318.74 | 111.21 | 1207.53 |
| vocabulary | 253.06 | 37.07 | 215.99 |
| MOE.expert_tp | 49064.71 | 3250.65 | 45814.06 |
| Total | 71673.00 | 5460.64 | 66212.35 |

Mean marker interval 0.899 µs.
Weight and prior-state floor 26.625 ms, 29.118 ms with repeated slice reads.
Expert workers spent 4039.9 µs on normalization and routing, 946.5 µs on scheduling, 1772.8 µs on the first wave, 38031.2 µs on remaining waves and 3900.8 µs on output.

#### Prefill 1024 starting at 4096

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 8824.79 | 2158.22 | 6666.57 |
| MAMBA.mixer | 8509.16 | 111.65 | 8397.50 |
| MAMBA.output | 8918.32 | 852.63 | 8065.69 |
| ATTENTION.input | 2091.87 | 278.03 | 1813.84 |
| ATTENTION.mixer | 11157.06 | 765.25 | 10391.81 |
| ATTENTION.output | 2351.24 | 222.43 | 2128.82 |
| vocabulary | 246.74 | 37.07 | 209.67 |
| MOE.expert_tp | 71770.78 | 6501.30 | 65269.48 |
| Total | 113869.97 | 10926.58 | 102943.38 |

Mean marker interval 0.899 µs.
Weight and prior-state floor 26.991 ms, 33.871 ms with repeated slice reads.
Expert workers spent 5765.5 µs on normalization and routing, 1288.7 µs on scheduling, 1731.4 µs on the first wave, 54814.8 µs on remaining waves and 7780.1 µs on output.

#### Prefill 1024 starting at 31744

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 8826.52 | 2158.22 | 6668.30 |
| MAMBA.mixer | 8507.58 | 111.65 | 8395.93 |
| MAMBA.output | 8919.79 | 852.63 | 8067.16 |
| ATTENTION.input | 2093.54 | 278.03 | 1815.51 |
| ATTENTION.mixer | 32173.29 | 5340.85 | 26832.43 |
| ATTENTION.output | 2603.49 | 222.43 | 2381.07 |
| vocabulary | 250.18 | 37.07 | 213.11 |
| MOE.expert_tp | 71711.29 | 6501.30 | 65209.98 |
| Total | 135085.68 | 15502.19 | 119583.49 |

Mean marker interval 0.903 µs.
Weight and prior-state floor 26.982 ms, 33.981 ms with repeated slice reads.
Expert workers spent 5773.4 µs on normalization and routing, 1287.9 µs on scheduling, 1739.2 µs on the first wave, 54773.2 µs on remaining waves and 7775.3 µs on output.

#### Writer stages at B1 after 32768

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 449.21 | 0.25 | 448.96 |
| MAMBA input | 367.50 | 625.97 | -258.47 |
| MAMBA mixer | 374.11 | 25.30 | 348.81 |
| MAMBA output | 41.20 | 247.30 | -206.10 |
| MAMBA TP and residual | 127.40 | 0.00 | 127.40 |
| ATTENTION norm and gather | 249.85 | 0.06 | 249.79 |
| ATTENTION input | 56.57 | 80.64 | -24.07 |
| ATTENTION mixer | 343.38 | 196.61 | 146.77 |
| ATTENTION output | 11.10 | 64.51 | -53.41 |
| ATTENTION TP and residual | 43.28 | 0.00 | 43.28 |
| MOE norm and gather | 297.47 | 0.24 | 297.23 |
| MOE selection | 246.60 | 30.93 | 215.66 |
| MOE expert projections | 1414.67 | 1665.72 | -251.05 |
| MOE TP and residual | 137.16 | 0.00 | 137.16 |
| head norm and gather | 15.20 | 0.01 | 15.19 |
| Vocabulary projection | 195.36 | 192.86 | 2.50 |
| Total | 4370.07 | 3130.41 | 1239.66 |

TP and residual include 16.57 µs to publish, 176.92 µs waiting, 47.35 µs to read contributions and 67.00 µs to add and store.

#### Decode B1 after 32768

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 1453.28 | 898.82 | 554.47 |
| ATTENTION.decode | 715.12 | 341.82 | 373.29 |
| MOE.decode | 2129.99 | 1696.90 | 433.09 |
| vocabulary | 211.79 | 192.87 | 18.92 |
| Total | 4510.18 | 3130.41 | 1379.77 |

Mean marker interval 0.901 µs.

#### Writer stages at B16 after 32768

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 722.86 | 0.41 | 722.45 |
| MAMBA input | 498.20 | 625.97 | -127.77 |
| MAMBA mixer | 1325.63 | 384.79 | 940.84 |
| MAMBA output | 41.35 | 247.30 | -205.94 |
| MAMBA TP and residual | 327.68 | 0.00 | 327.68 |
| ATTENTION norm and gather | 119.24 | 0.06 | 119.18 |
| ATTENTION input | 137.48 | 80.64 | 56.84 |
| ATTENTION mixer | 4042.23 | 3145.73 | 896.51 |
| ATTENTION output | 11.06 | 64.51 | -53.45 |
| ATTENTION TP and residual | 176.78 | 0.00 | 176.78 |
| MOE norm and gather | 514.99 | 0.24 | 514.75 |
| MOE selection | 401.74 | 30.93 | 370.81 |
| MOE expert projections | 12210.73 | 11417.17 | 793.55 |
| MOE TP and residual | 328.65 | 0.00 | 328.65 |
| head norm and gather | 36.78 | 0.01 | 36.77 |
| Vocabulary projection | 182.24 | 192.86 | -10.62 |
| Total | 21077.66 | 16190.63 | 4887.03 |

TP and residual include 20.99 µs to publish, 647.03 µs waiting, 96.99 µs to read contributions and 68.11 µs to add and store.

#### Decode B16 after 32768

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 2963.12 | 1258.46 | 1704.65 |
| ATTENTION.decode | 4511.64 | 3290.94 | 1220.70 |
| MOE.decode | 13492.47 | 11448.35 | 2044.12 |
| vocabulary | 220.25 | 192.87 | 27.38 |
| Total | 21187.48 | 16190.63 | 4996.85 |

Mean marker interval 0.901 µs.

#### Prefill 256 starting at 32768

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 2508.98 | 539.55 | 1969.42 |
| MAMBA.mixer | 2355.41 | 27.91 | 2327.50 |
| MAMBA.output | 3080.66 | 213.16 | 2867.50 |
| ATTENTION.input | 560.90 | 69.51 | 491.39 |
| ATTENTION.mixer | 9645.54 | 1361.69 | 8283.85 |
| ATTENTION.output | 869.89 | 55.61 | 814.28 |
| vocabulary | 249.30 | 37.07 | 212.23 |
| MOE.expert_tp | 38189.69 | 1625.33 | 36564.37 |
| Total | 57460.38 | 3929.83 | 53530.55 |

Mean marker interval 0.899 µs.
Weight and prior-state floor 25.991 ms, 26.911 ms with repeated slice reads.
Expert workers spent 2200.4 µs on normalization and routing, 813.7 µs on scheduling, 1902.3 µs on the first wave, 31043.7 µs on remaining waves and 1886.0 µs on output.

#### Prefill 512 starting at 32768

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 4605.70 | 1079.11 | 3526.59 |
| MAMBA.mixer | 4409.11 | 55.83 | 4353.28 |
| MAMBA.output | 5015.98 | 426.31 | 4589.66 |
| ATTENTION.input | 1071.97 | 139.02 | 932.96 |
| ATTENTION.mixer | 18796.04 | 2733.98 | 16062.06 |
| ATTENTION.output | 1459.36 | 111.21 | 1348.14 |
| vocabulary | 248.78 | 37.07 | 211.71 |
| MOE.expert_tp | 48933.19 | 3250.65 | 45682.54 |
| Total | 84540.12 | 7833.18 | 76706.94 |

Mean marker interval 0.901 µs.
Weight and prior-state floor 26.639 ms, 29.133 ms with repeated slice reads.
Expert workers spent 4044.3 µs on normalization and routing, 946.3 µs on scheduling, 1740.3 µs on the first wave, 37939.4 µs on remaining waves and 3897.9 µs on output.

#### Prefill 1024 starting at 32768

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 8833.71 | 2158.22 | 6675.49 |
| MAMBA.mixer | 8510.58 | 111.65 | 8398.92 |
| MAMBA.output | 8940.52 | 852.63 | 8087.89 |
| ATTENTION.input | 2092.83 | 278.03 | 1814.80 |
| ATTENTION.mixer | 32281.13 | 5510.32 | 26770.81 |
| ATTENTION.output | 2567.06 | 222.43 | 2344.63 |
| vocabulary | 249.57 | 37.07 | 212.50 |
| MOE.expert_tp | 71710.73 | 6501.30 | 65209.43 |
| Total | 135186.12 | 15671.65 | 119514.46 |

Mean marker interval 0.900 µs.
Weight and prior-state floor 27.024 ms, 34.135 ms with repeated slice reads.
Expert workers spent 5746.1 µs on normalization and routing, 1288.6 µs on scheduling, 1734.5 µs on the first wave, 54794.1 µs on remaining waves and 7787.3 µs on output.

#### Prefill 4096 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 35344.03 | 8632.88 | 26711.15 |
| MAMBA.mixer | 34043.59 | 446.62 | 33596.98 |
| MAMBA.output | 35742.96 | 3410.52 | 32332.44 |
| ATTENTION.input | 8371.39 | 1112.13 | 7259.26 |
| ATTENTION.mixer | 33578.83 | 1366.33 | 32212.50 |
| ATTENTION.output | 9286.14 | 889.70 | 8396.44 |
| vocabulary | 249.65 | 37.07 | 212.58 |
| MOE.expert_tp | 287727.75 | 26005.21 | 261722.53 |
| Total | 444344.33 | 41900.45 | 402443.88 |

Mean marker interval 0.901 µs.

#### Prefill 32768 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 282690.52 | 69063.03 | 213627.49 |
| MAMBA.mixer | 272350.43 | 3572.93 | 268777.50 |
| MAMBA.output | 285717.94 | 27284.16 | 258433.78 |
| ATTENTION.input | 66961.06 | 8897.01 | 58064.06 |
| ATTENTION.mixer | 634777.51 | 86851.75 | 547925.76 |
| ATTENTION.output | 77850.53 | 7117.61 | 70732.92 |
| vocabulary | 247.64 | 37.07 | 210.57 |
| MOE.expert_tp | 2297849.73 | 208041.72 | 2089808.01 |
| Total | 3918445.36 | 410865.26 | 3507580.09 |

Mean marker interval 0.900 µs.

Replaying HTTP seeds 1798290881678920143 through 1798290881678920147 yielded respective TTFT floors 23.7336, 22.8743, 23.4420, 22.8280 and 23.1698 ms. These include one decode read of 2.93457 ms at 128 cached positions. The later timing runs remain independent of the earlier HTTP gate.
