# Physical timing on 6b99aafd2d2

Snapshot 20261228-042212-6b99aafd2d2. Batch 16 shares the prefix through the penultimate page. Each row has its own last page and following decode input from a contiguous segment of the real fixture. Every row reads the full logical context. Cold prompt times use the single final vocabulary projection. Per-chunk head results are additional checks.

| Prefix | Batch | Routed experts summed over layers | Bytes per chip | DRAM ms | Step ms | Gap ms | DRAM utilization |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 1 | 138 | 1703564160 | 3.3273 | 5.2351 | 1.9079 | 63.56% |
| 4096 | 16 | 1294 | 8234595840 | 16.0832 | 23.5921 | 7.5089 | 68.17% |
| 32768 | 1 | 138 | 1879724928 | 3.6713 | 5.7890 | 2.1176 | 63.42% |
| 32768 | 16 | 1216 | 10650613248 | 20.8020 | 29.6796 | 8.8776 | 70.09% |
| 131072 | 1 | 138 | 2483704704 | 4.8510 | 7.2223 | 2.3713 | 67.17% |
| 131072 | 16 | 1163 | 20040758784 | 39.1421 | 52.2978 | 13.1557 | 74.84% |
| 1048576 | 1 | 138 | 8120849280 | 15.8610 | 20.9611 | 5.1001 | 75.67% |
| 1048576 | 16 | 956 | 109166753280 | 213.2163 | 288.1262 | 74.9099 | 74.00% |

| Tokens | Projection | FPU s | Elapsed s | Gap s | Tokens/s | FPU utilization |
|---|---:|---:|---:|---:|---:|---:|
| 128 | single head | 0.001304 | 0.053895 | 0.052590 | 2375.01 | 2.42% |
| 4096 | single head | 0.041900 | 0.769195 | 0.727295 | 5325.05 | 5.45% |
| 32768 | single head | 0.410865 | 6.660670 | 6.249805 | 4919.62 | 6.17% |
| 131072 | single head | 2.684554 | 34.944802 | 32.260248 | 3750.83 | 7.68% |
| 1048576 | single head | 99.219419 | 998.759932 | 899.540513 | 1049.88 | 9.93% |

The useful FPU figures above exclude correction products. Including those products gives the following costs before packing and scheduling losses.


| Tokens | Tile products | FPU s with splits | Extra s | FPU incl. splits |
|---|---:|---:|---:|---:|
| 128 | 6515968 | 0.002808 | 0.001504 | 5.21% |
| 4096 | 287277056 | 0.123810 | 0.081909 | 16.10% |
| 32768 | 3002257408 | 1.293902 | 0.883037 | 19.43% |
| 131072 | 21672448000 | 9.340314 | 6.655760 | 26.73% |
| 1048576 | 894933487616 | 385.695240 | 286.475821 | 38.62% |

| Tokens | Through device logits s | Readback ms | Inclusive s | Through logits FPU utilization |
|---|---:|---:|---:|---:|
| 128 | 0.050083 | 3.815 | 0.053898 | 2.60% |
| 4096 | 0.757654 | 11.541 | 0.769195 | 5.53% |
| 32768 | 6.656613 | 4.058 | 6.660670 | 6.17% |
| 131072 | 34.940858 | 3.944 | 34.944802 | 7.68% |
| 1048576 | 998.755877 | 4.054 | 998.759932 | 9.93% |

| Restored | Suffix | FPU ms | DRAM ms | With repeat reads ms | Elapsed ms | Utilization |
|---|---:|---:|---:|---:|---:|---:|
| 4096 | 128 | 1.389 | 33.081 | 33.766 | 64.188 | 51.54% |
| 4096 | 256 | 2.744 | 35.090 | 36.522 | 85.360 | 41.11% |
| 4096 | 512 | 5.461 | 35.663 | 40.113 | 121.326 | 29.39% |
| 4096 | 1024 | 10.927 | 36.072 | 49.327 | 196.871 | 18.32% |
| 32768 | 128 | 1.982 | 32.588 | 33.485 | 69.940 | 46.59% |
| 32768 | 256 | 3.930 | 35.142 | 36.533 | 96.238 | 36.52% |
| 32768 | 512 | 7.833 | 35.785 | 40.462 | 143.041 | 25.02% |
| 32768 | 1024 | 15.672 | 36.234 | 49.464 | 232.574 | 15.58% |
| 131072 | 128 | 4.016 | 32.125 | 33.193 | 95.682 | 33.57% |
| 131072 | 256 | 7.997 | 34.770 | 36.529 | 131.749 | 26.39% |
| 131072 | 512 | 15.968 | 35.856 | 40.936 | 217.481 | 16.49% |
| 131072 | 1024 | 31.940 | 36.668 | 50.120 | 361.408 | 10.15% |
| 1047552 | 128 | 22.975 | 38.576 | 40.481 | 275.382 | 14.01% |
| 1047552 | 256 | 45.915 | 41.282 | 43.545 | 480.495 | 9.56% |
| 1047552 | 512 | 91.804 | 41.995 | 47.857 | 925.517 | 9.92% |
| 1047552 | 1024 | 183.613 | 42.636 | 56.088 | 1867.315 | 9.83% |

| Decode | Stage | Measured µs | Floor µs | Gap µs |
|---|---:|---:|---:|---:|
| B1 at 4096 | MAMBA.decode | 1684.78 | 958.71 | 726.07 |
| B1 at 4096 | ATTENTION.decode | 693.33 | 258.88 | 434.45 |
| B1 at 4096 | MOE.decode | 2604.45 | 1916.81 | 687.64 |
| B1 at 4096 | vocabulary | 212.55 | 192.87 | 19.68 |
| B16 at 4096 | MAMBA.decode | 3582.35 | 1324.87 | 2257.48 |
| B16 at 4096 | ATTENTION.decode | 1937.04 | 996.16 | 940.88 |
| B16 at 4096 | MOE.decode | 17759.87 | 13569.29 | 4190.58 |
| B16 at 4096 | vocabulary | 218.79 | 192.87 | 25.92 |
| B1 at 32768 | MAMBA.decode | 1685.21 | 958.71 | 726.49 |
| B1 at 32768 | ATTENTION.decode | 1224.12 | 602.94 | 621.17 |
| B1 at 32768 | MOE.decode | 2604.81 | 1916.81 | 688.00 |
| B1 at 32768 | vocabulary | 212.27 | 192.87 | 19.40 |
| B16 at 32768 | MAMBA.decode | 3584.84 | 1324.87 | 2259.96 |
| B16 at 32768 | ATTENTION.decode | 8894.88 | 6501.18 | 2393.70 |
| B16 at 32768 | MOE.decode | 16798.90 | 12783.05 | 4015.85 |
| B16 at 32768 | vocabulary | 220.51 | 192.87 | 27.64 |
| B1 at 131072 | MAMBA.decode | 1684.99 | 958.71 | 726.28 |
| B1 at 131072 | ATTENTION.decode | 2648.21 | 1782.59 | 865.62 |
| B1 at 131072 | MOE.decode | 2605.50 | 1916.81 | 688.69 |
| B1 at 131072 | vocabulary | 214.13 | 192.87 | 21.25 |
| B16 at 131072 | MAMBA.decode | 3585.39 | 1324.87 | 2260.51 |
| B16 at 131072 | ATTENTION.decode | 32211.48 | 25375.55 | 6835.93 |
| B16 at 131072 | MOE.decode | 16141.48 | 12248.81 | 3892.67 |
| B16 at 131072 | vocabulary | 220.14 | 192.87 | 27.26 |
| B1 at 1048576 | MAMBA.decode | 1688.46 | 958.71 | 729.75 |
| B1 at 1048576 | ATTENTION.decode | 16298.99 | 12792.64 | 3506.35 |
| B1 at 1048576 | MOE.decode | 2610.27 | 1916.81 | 693.46 |
| B1 at 1048576 | vocabulary | 214.58 | 192.87 | 21.70 |
| B16 at 1048576 | MAMBA.decode | 3662.90 | 1324.87 | 2338.02 |
| B16 at 1048576 | ATTENTION.decode | 260244.05 | 201536.32 | 58707.73 |
| B16 at 1048576 | MOE.decode | 13499.67 | 10162.25 | 3337.42 |
| B16 at 1048576 | vocabulary | 216.71 | 192.87 | 23.83 |

| Prompt | Stage | Measured µs | Floor µs | Gap µs |
|---|---:|---:|---:|---:|
| 128 | MAMBA.input | 2168.51 | 269.78 | 1898.73 |
| 128 | MAMBA.mixer | 2899.32 | 13.96 | 2885.37 |
| 128 | MAMBA.output | 2644.49 | 106.58 | 2537.91 |
| 128 | ATTENTION.input | 803.77 | 34.75 | 769.02 |
| 128 | ATTENTION.mixer | 294.55 | 1.65 | 292.89 |
| 128 | ATTENTION.output | 825.64 | 27.80 | 797.84 |
| 128 | vocabulary | 252.78 | 37.07 | 215.71 |
| 128 | MOE.expert_tp | 39467.18 | 812.66 | 38654.52 |
| 4096 | MAMBA.input | 73462.93 | 8632.88 | 64830.05 |
| 4096 | MAMBA.mixer | 77643.88 | 446.62 | 77197.26 |
| 4096 | MAMBA.output | 58112.81 | 3410.52 | 54702.29 |
| 4096 | ATTENTION.input | 19995.43 | 1112.13 | 18883.30 |
| 4096 | ATTENTION.mixer | 42608.93 | 1366.33 | 41242.61 |
| 4096 | ATTENTION.output | 15503.24 | 889.70 | 14613.54 |
| 4096 | vocabulary | 249.75 | 37.07 | 212.68 |
| 4096 | MOE.expert_tp | 484085.85 | 26005.21 | 458080.64 |
| 32768 | MAMBA.input | 587730.64 | 69063.03 | 518667.61 |
| 32768 | MAMBA.mixer | 621165.41 | 3572.93 | 617592.48 |
| 32768 | MAMBA.output | 417549.44 | 27284.16 | 390265.28 |
| 32768 | ATTENTION.input | 159977.46 | 8897.01 | 151080.45 |
| 32768 | ATTENTION.mixer | 913305.28 | 86851.75 | 826453.53 |
| 32768 | ATTENTION.output | 113624.71 | 7117.61 | 106507.10 |
| 32768 | vocabulary | 252.40 | 37.07 | 215.33 |
| 32768 | MOE.expert_tp | 3763703.89 | 208041.72 | 3555662.17 |
| 131072 | MAMBA.input | 2350906.56 | 276252.11 | 2074654.45 |
| 131072 | MAMBA.mixer | 2484668.43 | 14291.70 | 2470376.72 |
| 131072 | MAMBA.output | 1657352.20 | 109136.64 | 1548215.56 |
| 131072 | ATTENTION.input | 639943.98 | 35588.03 | 604355.95 |
| 131072 | ATTENTION.mixer | 11099276.53 | 1388611.19 | 9710665.34 |
| 131072 | ATTENTION.output | 536390.19 | 28470.43 | 507919.76 |
| 131072 | vocabulary | 251.54 | 37.07 | 214.47 |
| 131072 | MOE.expert_tp | 15009654.46 | 832166.86 | 14177487.60 |
| 1048576 | MAMBA.input | 18805518.79 | 2210016.91 | 16595501.89 |
| 1048576 | MAMBA.mixer | 19875329.71 | 114333.62 | 19760996.09 |
| 1048576 | MAMBA.output | 20707423.26 | 873093.10 | 19834330.16 |
| 1048576 | ATTENTION.input | 5116368.48 | 284704.27 | 4831664.20 |
| 1048576 | ATTENTION.mixer | 631854417.65 | 88852135.94 | 543002281.71 |
| 1048576 | ATTENTION.output | 70646180.27 | 227763.42 | 70418416.85 |
| 1048576 | vocabulary | 246.74 | 37.07 | 209.67 |
| 1048576 | MOE.expert_tp | 133520769.97 | 6657334.88 | 126863435.08 |

| Restored Suffix | Stage | Measured µs | Floor µs | Gap µs |
|---|---:|---:|---:|---:|
| 128 at 4096 | MAMBA.input | 3334.24 | 269.78 | 3064.46 |
| 128 at 4096 | MAMBA.mixer | 2897.99 | 13.96 | 2884.03 |
| 128 at 4096 | MAMBA.output | 3099.65 | 106.58 | 2993.07 |
| 128 at 4096 | ATTENTION.input | 804.12 | 34.75 | 769.36 |
| 128 at 4096 | ATTENTION.mixer | 2410.28 | 86.39 | 2323.89 |
| 128 at 4096 | ATTENTION.output | 827.92 | 27.80 | 800.11 |
| 128 at 4096 | vocabulary | 248.23 | 37.07 | 211.16 |
| 128 at 4096 | MOE.expert_tp | 45809.00 | 812.66 | 44996.33 |
| 256 at 4096 | MAMBA.input | 5480.09 | 539.55 | 4940.53 |
| 256 at 4096 | MAMBA.mixer | 5263.41 | 27.91 | 5235.50 |
| 256 at 4096 | MAMBA.output | 4785.02 | 213.16 | 4571.87 |
| 256 at 4096 | ATTENTION.input | 1403.27 | 69.51 | 1333.76 |
| 256 at 4096 | ATTENTION.mixer | 4195.10 | 175.42 | 4019.67 |
| 256 at 4096 | ATTENTION.output | 1267.05 | 55.61 | 1211.45 |
| 256 at 4096 | vocabulary | 247.80 | 37.07 | 210.73 |
| 256 at 4096 | MOE.expert_tp | 57676.34 | 1625.33 | 56051.02 |
| 512 at 4096 | MAMBA.input | 9770.40 | 1079.11 | 8691.29 |
| 512 at 4096 | MAMBA.mixer | 9984.72 | 55.83 | 9928.89 |
| 512 at 4096 | MAMBA.output | 7445.99 | 426.31 | 7019.68 |
| 512 at 4096 | ATTENTION.input | 2598.23 | 139.02 | 2459.21 |
| 512 at 4096 | ATTENTION.mixer | 7776.31 | 361.44 | 7414.87 |
| 512 at 4096 | ATTENTION.output | 1953.81 | 111.21 | 1842.60 |
| 512 at 4096 | vocabulary | 246.67 | 37.07 | 209.60 |
| 512 at 4096 | MOE.expert_tp | 75620.58 | 3250.65 | 72369.92 |
| 1024 at 4096 | MAMBA.input | 18359.45 | 2158.22 | 16201.23 |
| 1024 at 4096 | MAMBA.mixer | 19409.95 | 111.65 | 19298.29 |
| 1024 at 4096 | MAMBA.output | 12760.39 | 852.63 | 11907.76 |
| 1024 at 4096 | ATTENTION.input | 5008.15 | 278.03 | 4730.12 |
| 1024 at 4096 | ATTENTION.mixer | 14516.97 | 765.25 | 13751.72 |
| 1024 at 4096 | ATTENTION.output | 3376.75 | 222.43 | 3154.32 |
| 1024 at 4096 | vocabulary | 253.14 | 37.07 | 216.07 |
| 1024 at 4096 | MOE.expert_tp | 116849.58 | 6501.30 | 110348.28 |
| 128 at 32768 | MAMBA.input | 3332.23 | 269.78 | 3062.45 |
| 128 at 32768 | MAMBA.mixer | 2900.06 | 13.96 | 2886.10 |
| 128 at 32768 | MAMBA.output | 3092.95 | 106.58 | 2986.37 |
| 128 at 32768 | ATTENTION.input | 807.87 | 34.75 | 773.12 |
| 128 at 32768 | ATTENTION.mixer | 8145.75 | 679.52 | 7466.23 |
| 128 at 32768 | ATTENTION.output | 825.08 | 27.80 | 797.28 |
| 128 at 32768 | vocabulary | 247.09 | 37.07 | 210.02 |
| 128 at 32768 | MOE.expert_tp | 45446.60 | 812.66 | 44633.94 |
| 256 at 32768 | MAMBA.input | 5479.07 | 539.55 | 4939.52 |
| 256 at 32768 | MAMBA.mixer | 5260.79 | 27.91 | 5232.87 |
| 256 at 32768 | MAMBA.output | 4786.74 | 213.16 | 4573.58 |
| 256 at 32768 | ATTENTION.input | 1400.85 | 69.51 | 1331.34 |
| 256 at 32768 | ATTENTION.mixer | 15100.85 | 1361.69 | 13739.16 |
| 256 at 32768 | ATTENTION.output | 1342.17 | 55.61 | 1286.56 |
| 256 at 32768 | vocabulary | 247.80 | 37.07 | 210.73 |
| 256 at 32768 | MOE.expert_tp | 57356.69 | 1625.33 | 55731.36 |
| 512 at 32768 | MAMBA.input | 9771.02 | 1079.11 | 8691.91 |
| 512 at 32768 | MAMBA.mixer | 9986.35 | 55.83 | 9930.52 |
| 512 at 32768 | MAMBA.output | 7457.84 | 426.31 | 7031.53 |
| 512 at 32768 | ATTENTION.input | 2598.00 | 139.02 | 2458.99 |
| 512 at 32768 | ATTENTION.mixer | 29324.97 | 2733.98 | 26591.00 |
| 512 at 32768 | ATTENTION.output | 2165.25 | 111.21 | 2054.04 |
| 512 at 32768 | vocabulary | 250.96 | 37.07 | 213.89 |
| 512 at 32768 | MOE.expert_tp | 75905.59 | 3250.65 | 72654.94 |
| 1024 at 32768 | MAMBA.input | 18362.82 | 2158.22 | 16204.60 |
| 1024 at 32768 | MAMBA.mixer | 19409.28 | 111.65 | 19297.63 |
| 1024 at 32768 | MAMBA.output | 12794.18 | 852.63 | 11941.55 |
| 1024 at 32768 | ATTENTION.input | 5002.21 | 278.03 | 4724.18 |
| 1024 at 32768 | ATTENTION.mixer | 48037.86 | 5510.32 | 42527.54 |
| 1024 at 32768 | ATTENTION.output | 3510.55 | 222.43 | 3288.12 |
| 1024 at 32768 | vocabulary | 251.30 | 37.07 | 214.23 |
| 1024 at 32768 | MOE.expert_tp | 117123.61 | 6501.30 | 110622.31 |
| 128 at 131072 | MAMBA.input | 3333.45 | 269.78 | 3063.67 |
| 128 at 131072 | MAMBA.mixer | 2899.79 | 13.96 | 2885.83 |
| 128 at 131072 | MAMBA.output | 3090.72 | 106.58 | 2984.14 |
| 128 at 131072 | ATTENTION.input | 804.75 | 34.75 | 770.00 |
| 128 at 131072 | ATTENTION.mixer | 26775.08 | 2713.12 | 24061.96 |
| 128 at 131072 | ATTENTION.output | 836.05 | 27.80 | 808.25 |
| 128 at 131072 | vocabulary | 252.65 | 37.07 | 215.58 |
| 128 at 131072 | MOE.expert_tp | 44191.47 | 812.66 | 43378.81 |
| 256 at 131072 | MAMBA.input | 5480.21 | 539.55 | 4940.65 |
| 256 at 131072 | MAMBA.mixer | 5259.36 | 27.91 | 5231.45 |
| 256 at 131072 | MAMBA.output | 4799.72 | 213.16 | 4586.57 |
| 256 at 131072 | ATTENTION.input | 1399.33 | 69.51 | 1329.82 |
| 256 at 131072 | ATTENTION.mixer | 50387.38 | 5428.90 | 44958.49 |
| 256 at 131072 | ATTENTION.output | 1871.05 | 55.61 | 1815.44 |
| 256 at 131072 | vocabulary | 244.44 | 37.07 | 207.36 |
| 256 at 131072 | MOE.expert_tp | 55896.54 | 1625.33 | 54271.22 |
| 512 at 131072 | MAMBA.input | 9770.38 | 1079.11 | 8691.27 |
| 512 at 131072 | MAMBA.mixer | 9982.85 | 55.83 | 9927.02 |
| 512 at 131072 | MAMBA.output | 7445.27 | 426.31 | 7018.95 |
| 512 at 131072 | ATTENTION.input | 2598.17 | 139.02 | 2459.16 |
| 512 at 131072 | ATTENTION.mixer | 99931.01 | 10868.38 | 89062.62 |
| 512 at 131072 | ATTENTION.output | 2965.45 | 111.21 | 2854.24 |
| 512 at 131072 | vocabulary | 252.51 | 37.07 | 215.44 |
| 512 at 131072 | MOE.expert_tp | 75795.66 | 3250.65 | 72545.01 |
| 1024 at 131072 | MAMBA.input | 18368.50 | 2158.22 | 16210.28 |
| 1024 at 131072 | MAMBA.mixer | 19409.95 | 111.65 | 19298.29 |
| 1024 at 131072 | MAMBA.output | 12888.57 | 852.63 | 12035.94 |
| 1024 at 131072 | ATTENTION.input | 5000.43 | 278.03 | 4722.40 |
| 1024 at 131072 | ATTENTION.mixer | 163788.33 | 21779.14 | 142009.19 |
| 1024 at 131072 | ATTENTION.output | 5377.74 | 222.43 | 5155.31 |
| 1024 at 131072 | vocabulary | 250.57 | 37.07 | 213.50 |
| 1024 at 131072 | MOE.expert_tp | 117396.09 | 6501.30 | 110894.79 |
| 128 at 1047552 | MAMBA.input | 3331.75 | 269.78 | 3061.97 |
| 128 at 1047552 | MAMBA.mixer | 2899.10 | 13.96 | 2885.14 |
| 128 at 1047552 | MAMBA.output | 3076.34 | 106.58 | 2969.77 |
| 128 at 1047552 | ATTENTION.input | 803.97 | 34.75 | 769.21 |
| 128 at 1047552 | ATTENTION.mixer | 200581.88 | 21672.23 | 178909.66 |
| 128 at 1047552 | ATTENTION.output | 2015.65 | 27.80 | 1987.85 |
| 128 at 1047552 | vocabulary | 250.66 | 37.07 | 213.59 |
| 128 at 1047552 | MOE.expert_tp | 41350.60 | 812.66 | 40537.93 |
| 256 at 1047552 | MAMBA.input | 5472.59 | 539.55 | 4933.03 |
| 256 at 1047552 | MAMBA.mixer | 5259.81 | 27.91 | 5231.90 |
| 256 at 1047552 | MAMBA.output | 4860.34 | 213.16 | 4647.18 |
| 256 at 1047552 | ATTENTION.input | 1398.23 | 69.51 | 1328.72 |
| 256 at 1047552 | ATTENTION.mixer | 370774.68 | 43347.10 | 327427.58 |
| 256 at 1047552 | ATTENTION.output | 5676.29 | 55.61 | 5620.68 |
| 256 at 1047552 | vocabulary | 239.95 | 37.07 | 202.88 |
| 256 at 1047552 | MOE.expert_tp | 51110.55 | 1625.33 | 49485.22 |
| 512 at 1047552 | MAMBA.input | 9765.05 | 1079.11 | 8685.94 |
| 512 at 1047552 | MAMBA.mixer | 9983.88 | 55.83 | 9928.05 |
| 512 at 1047552 | MAMBA.output | 7693.91 | 426.31 | 7267.60 |
| 512 at 1047552 | ATTENTION.input | 2602.25 | 139.02 | 2463.24 |
| 512 at 1047552 | ATTENTION.mixer | 740031.27 | 86704.79 | 653326.48 |
| 512 at 1047552 | ATTENTION.output | 13069.19 | 111.21 | 12957.98 |
| 512 at 1047552 | vocabulary | 247.18 | 37.07 | 210.11 |
| 512 at 1047552 | MOE.expert_tp | 72444.54 | 3250.65 | 69193.89 |
| 1024 at 1047552 | MAMBA.input | 18363.70 | 2158.22 | 16205.48 |
| 1024 at 1047552 | MAMBA.mixer | 19408.91 | 111.65 | 19297.26 |
| 1024 at 1047552 | MAMBA.output | 24369.83 | 852.63 | 23517.20 |
| 1024 at 1047552 | ATTENTION.input | 4997.18 | 278.03 | 4719.14 |
| 1024 at 1047552 | ATTENTION.mixer | 1213672.89 | 173451.95 | 1040220.95 |
| 1024 at 1047552 | ATTENTION.output | 174229.02 | 222.43 | 174006.59 |
| 1024 at 1047552 | vocabulary | 247.84 | 37.07 | 210.77 |
| 1024 at 1047552 | MOE.expert_tp | 137921.44 | 6501.30 | 131420.14 |

#### Prefill 128 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 2168.51 | 269.78 | 1898.73 |
| MAMBA.mixer | 2899.32 | 13.96 | 2885.37 |
| MAMBA.output | 2644.49 | 106.58 | 2537.91 |
| ATTENTION.input | 803.77 | 34.75 | 769.02 |
| ATTENTION.mixer | 294.55 | 1.65 | 292.89 |
| ATTENTION.output | 825.64 | 27.80 | 797.84 |
| vocabulary | 252.78 | 37.07 | 215.71 |
| MOE.expert_tp | 39467.18 | 812.66 | 38654.52 |
| Total | 49356.25 | 1304.26 | 48051.99 |

Mean marker interval 0.901 µs.
Weight and prior-state floor 26.855 ms, 27.248 ms with repeated slice reads.
Expert workers spent 1848.8 µs on normalization and routing, 744.8 µs on scheduling, 2326.5 µs on the first wave, 32842.6 µs on remaining waves and 1354.7 µs on output.

#### Prefill 128 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 2170.86 | 269.78 | 1901.08 |
| MAMBA.mixer | 2900.17 | 13.96 | 2886.21 |
| MAMBA.output | 2636.35 | 106.58 | 2529.77 |
| ATTENTION.input | 804.41 | 34.75 | 769.65 |
| ATTENTION.mixer | 294.03 | 1.65 | 292.37 |
| ATTENTION.output | 825.18 | 27.80 | 797.37 |
| vocabulary | 249.76 | 37.07 | 212.69 |
| MOE.expert_tp | 35942.16 | 812.66 | 35129.49 |
| Total | 45822.91 | 1304.26 | 44518.65 |

Mean marker interval 0.902 µs.
Weight and prior-state floor 23.518 ms, 24.017 ms with repeated slice reads.
Expert workers spent 1857.0 µs on normalization and routing, 744.9 µs on scheduling, 2326.9 µs on the first wave, 29356.3 µs on remaining waves and 1321.0 µs on output.

#### Prefill 128 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 2169.99 | 269.78 | 1900.21 |
| MAMBA.mixer | 2900.34 | 13.96 | 2886.39 |
| MAMBA.output | 2640.61 | 106.58 | 2534.03 |
| ATTENTION.input | 806.14 | 34.75 | 771.38 |
| ATTENTION.mixer | 296.13 | 1.65 | 294.48 |
| ATTENTION.output | 821.61 | 27.80 | 793.80 |
| vocabulary | 249.54 | 37.07 | 212.47 |
| MOE.expert_tp | 34823.16 | 812.66 | 34010.49 |
| Total | 44707.51 | 1304.26 | 43403.25 |

Mean marker interval 0.901 µs.
Weight and prior-state floor 22.460 ms, 23.009 ms with repeated slice reads.
Expert workers spent 1852.7 µs on normalization and routing, 744.8 µs on scheduling, 2317.8 µs on the first wave, 28199.1 µs on remaining waves and 1352.6 µs on output.

#### Prefill 128 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 2171.16 | 269.78 | 1901.38 |
| MAMBA.mixer | 2901.10 | 13.96 | 2887.14 |
| MAMBA.output | 2634.56 | 106.58 | 2527.98 |
| ATTENTION.input | 803.30 | 34.75 | 768.55 |
| ATTENTION.mixer | 293.77 | 1.65 | 292.12 |
| ATTENTION.output | 821.68 | 27.80 | 793.88 |
| vocabulary | 247.50 | 37.07 | 210.43 |
| MOE.expert_tp | 35590.39 | 812.66 | 34777.73 |
| Total | 45463.46 | 1304.26 | 44159.20 |

Mean marker interval 0.903 µs.
Weight and prior-state floor 23.156 ms, 23.660 ms with repeated slice reads.
Expert workers spent 1848.3 µs on normalization and routing, 744.9 µs on scheduling, 2315.2 µs on the first wave, 28993.9 µs on remaining waves and 1337.0 µs on output.

#### Prefill 128 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 2173.49 | 269.78 | 1903.71 |
| MAMBA.mixer | 2900.72 | 13.96 | 2886.77 |
| MAMBA.output | 2638.47 | 106.58 | 2531.89 |
| ATTENTION.input | 804.80 | 34.75 | 770.05 |
| ATTENTION.mixer | 297.10 | 1.65 | 295.44 |
| ATTENTION.output | 816.23 | 27.80 | 788.43 |
| vocabulary | 252.70 | 37.07 | 215.63 |
| MOE.expert_tp | 35058.23 | 812.66 | 34245.57 |
| Total | 44941.74 | 1304.26 | 43637.48 |

Mean marker interval 0.902 µs.
Weight and prior-state floor 22.672 ms, 23.236 ms with repeated slice reads.
Expert workers spent 1860.8 µs on normalization and routing, 744.9 µs on scheduling, 2309.7 µs on the first wave, 28485.4 µs on remaining waves and 1327.2 µs on output.

#### Prefill 128 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 2169.84 | 269.78 | 1900.06 |
| MAMBA.mixer | 2901.35 | 13.96 | 2887.39 |
| MAMBA.output | 2633.76 | 106.58 | 2527.18 |
| ATTENTION.input | 804.20 | 34.75 | 769.45 |
| ATTENTION.mixer | 294.47 | 1.65 | 292.81 |
| ATTENTION.output | 820.74 | 27.80 | 792.94 |
| vocabulary | 247.78 | 37.07 | 210.71 |
| MOE.expert_tp | 35172.61 | 812.66 | 34359.95 |
| Total | 45044.75 | 1304.26 | 43740.49 |

Mean marker interval 0.905 µs.
Weight and prior-state floor 22.843 ms, 23.387 ms with repeated slice reads.
Expert workers spent 1857.3 µs on normalization and routing, 744.9 µs on scheduling, 2315.7 µs on the first wave, 28598.9 µs on remaining waves and 1338.6 µs on output.

#### Prefill 1024 starting at 3072

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 18371.07 | 2158.22 | 16212.85 |
| MAMBA.mixer | 19412.26 | 111.65 | 19300.61 |
| MAMBA.output | 12807.06 | 852.63 | 11954.43 |
| ATTENTION.input | 5002.22 | 278.03 | 4724.19 |
| ATTENTION.mixer | 14194.10 | 595.78 | 13598.32 |
| ATTENTION.output | 3291.76 | 222.43 | 3069.33 |
| vocabulary | 246.15 | 37.07 | 209.08 |
| MOE.expert_tp | 116789.19 | 6501.30 | 110287.89 |
| Total | 190113.81 | 10757.12 | 179356.69 |

Mean marker interval 0.901 µs.
Weight and prior-state floor 36.150 ms, 49.199 ms with repeated slice reads.
Expert workers spent 10650.9 µs on normalization and routing, 1282.8 µs on scheduling, 2478.0 µs on the first wave, 91277.1 µs on remaining waves and 10597.4 µs on output.

#### Writer stages at B1 after 4096

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 621.66 | 0.26 | 621.40 |
| MAMBA input | 245.33 | 653.18 | -407.86 |
| MAMBA mixer | 513.62 | 25.71 | 487.91 |
| MAMBA output | 65.97 | 279.55 | -213.58 |
| MAMBA TP and residual | 142.73 | 0.00 | 142.73 |
| ATTENTION norm and gather | 168.80 | 0.06 | 168.73 |
| ATTENTION input | 86.55 | 80.64 | 5.91 |
| ATTENTION mixer | 249.53 | 49.15 | 200.38 |
| ATTENTION output | 101.02 | 129.02 | -28.01 |
| ATTENTION TP and residual | 44.37 | 0.00 | 44.37 |
| MOE norm and gather | 429.22 | 0.24 | 428.98 |
| MOE selection | 221.25 | 61.85 | 159.41 |
| MOE expert projections | 1759.41 | 1854.72 | -95.31 |
| MOE TP and residual | 156.58 | 0.00 | 156.58 |
| head norm and gather | 15.32 | 0.01 | 15.31 |
| Vocabulary projection | 195.92 | 192.86 | 3.06 |
| Total | 5017.28 | 3327.27 | 1690.01 |

TP and residual include 17.30 µs to publish, 204.48 µs waiting, 42.87 µs to read contributions and 79.03 µs to add and store.

#### Decode B1 after 4096

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 1684.78 | 958.71 | 726.07 |
| ATTENTION.decode | 693.33 | 258.88 | 434.45 |
| MOE.decode | 2604.45 | 1916.81 | 687.64 |
| vocabulary | 212.55 | 192.87 | 19.68 |
| Total | 5195.12 | 3327.27 | 1867.84 |

Mean marker interval 0.900 µs.

#### Writer stages at B16 after 4096

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 687.11 | 0.72 | 686.38 |
| MAMBA input | 652.26 | 653.18 | -0.92 |
| MAMBA mixer | 1606.25 | 391.41 | 1214.84 |
| MAMBA output | 65.88 | 279.55 | -213.67 |
| MAMBA TP and residual | 519.93 | 0.00 | 519.93 |
| ATTENTION norm and gather | 187.32 | 0.06 | 187.26 |
| ATTENTION input | 238.48 | 80.64 | 157.84 |
| ATTENTION mixer | 1291.20 | 786.43 | 504.77 |
| ATTENTION output | 51.10 | 129.02 | -77.93 |
| ATTENTION TP and residual | 131.23 | 0.00 | 131.23 |
| MOE norm and gather | 425.95 | 0.24 | 425.71 |
| MOE selection | 559.00 | 61.85 | 497.15 |
| MOE expert projections | 16262.75 | 13507.20 | 2755.55 |
| MOE TP and residual | 473.87 | 0.00 | 473.87 |
| head norm and gather | 35.65 | 0.01 | 35.64 |
| Vocabulary projection | 181.90 | 192.86 | -10.96 |
| Total | 23369.88 | 16083.20 | 7286.68 |

TP and residual include 24.02 µs to publish, 892.16 µs waiting, 129.76 µs to read contributions and 79.09 µs to add and store.

#### Decode B16 after 4096

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 3582.35 | 1324.87 | 2257.48 |
| ATTENTION.decode | 1937.04 | 996.16 | 940.88 |
| MOE.decode | 17759.87 | 13569.29 | 4190.58 |
| vocabulary | 218.79 | 192.87 | 25.92 |
| Total | 23498.06 | 16083.19 | 7414.86 |

Mean marker interval 0.910 µs.

#### Prefill 128 starting at 4096

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 3334.24 | 269.78 | 3064.46 |
| MAMBA.mixer | 2897.99 | 13.96 | 2884.03 |
| MAMBA.output | 3099.65 | 106.58 | 2993.07 |
| ATTENTION.input | 804.12 | 34.75 | 769.36 |
| ATTENTION.mixer | 2410.28 | 86.39 | 2323.89 |
| ATTENTION.output | 827.92 | 27.80 | 800.11 |
| vocabulary | 248.23 | 37.07 | 211.16 |
| MOE.expert_tp | 45809.00 | 812.66 | 44996.33 |
| Total | 59431.41 | 1388.99 | 58042.42 |

Mean marker interval 0.899 µs.
Weight and prior-state floor 33.081 ms, 33.766 ms with repeated slice reads.
Expert workers spent 1858.1 µs on normalization and routing, 895.2 µs on scheduling, 2386.2 µs on the first wave, 37391.4 µs on remaining waves and 1724.1 µs on output.

#### Prefill 256 starting at 4096

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 5480.09 | 539.55 | 4940.53 |
| MAMBA.mixer | 5263.41 | 27.91 | 5235.50 |
| MAMBA.output | 4785.02 | 213.16 | 4571.87 |
| ATTENTION.input | 1403.27 | 69.51 | 1333.76 |
| ATTENTION.mixer | 4195.10 | 175.42 | 4019.67 |
| ATTENTION.output | 1267.05 | 55.61 | 1211.45 |
| vocabulary | 247.80 | 37.07 | 210.73 |
| MOE.expert_tp | 57676.34 | 1625.33 | 56051.02 |
| Total | 80318.09 | 2743.56 | 77574.53 |

Mean marker interval 0.900 µs.
Weight and prior-state floor 35.090 ms, 36.522 ms with repeated slice reads.
Expert workers spent 3383.6 µs on normalization and routing, 836.9 µs on scheduling, 2762.0 µs on the first wave, 47609.6 µs on remaining waves and 2680.8 µs on output.

#### Prefill 512 starting at 4096

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 9770.40 | 1079.11 | 8691.29 |
| MAMBA.mixer | 9984.72 | 55.83 | 9928.89 |
| MAMBA.output | 7445.99 | 426.31 | 7019.68 |
| ATTENTION.input | 2598.23 | 139.02 | 2459.21 |
| ATTENTION.mixer | 7776.31 | 361.44 | 7414.87 |
| ATTENTION.output | 1953.81 | 111.21 | 1842.60 |
| vocabulary | 246.67 | 37.07 | 209.60 |
| MOE.expert_tp | 75620.58 | 3250.65 | 72369.92 |
| Total | 115396.70 | 5460.64 | 109936.06 |

Mean marker interval 0.899 µs.
Weight and prior-state floor 35.663 ms, 40.113 ms with repeated slice reads.
Expert workers spent 6435.6 µs on normalization and routing, 979.7 µs on scheduling, 2649.1 µs on the first wave, 59805.3 µs on remaining waves and 5336.3 µs on output.

#### Prefill 1024 starting at 4096

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 18359.45 | 2158.22 | 16201.23 |
| MAMBA.mixer | 19409.95 | 111.65 | 19298.29 |
| MAMBA.output | 12760.39 | 852.63 | 11907.76 |
| ATTENTION.input | 5008.15 | 278.03 | 4730.12 |
| ATTENTION.mixer | 14516.97 | 765.25 | 13751.72 |
| ATTENTION.output | 3376.75 | 222.43 | 3154.32 |
| vocabulary | 253.14 | 37.07 | 216.07 |
| MOE.expert_tp | 116849.58 | 6501.30 | 110348.28 |
| Total | 190534.38 | 10926.58 | 179607.80 |

Mean marker interval 0.901 µs.
Weight and prior-state floor 36.072 ms, 49.327 ms with repeated slice reads.
Expert workers spent 10665.5 µs on normalization and routing, 1281.7 µs on scheduling, 2501.2 µs on the first wave, 91411.1 µs on remaining waves and 10553.1 µs on output.

#### Prefill 1024 starting at 31744

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 18365.45 | 2158.22 | 16207.23 |
| MAMBA.mixer | 19411.98 | 111.65 | 19300.32 |
| MAMBA.output | 12792.83 | 852.63 | 11940.20 |
| ATTENTION.input | 4999.22 | 278.03 | 4721.19 |
| ATTENTION.mixer | 47702.89 | 5340.85 | 42362.03 |
| ATTENTION.output | 3622.74 | 222.43 | 3400.32 |
| vocabulary | 249.84 | 37.07 | 212.77 |
| MOE.expert_tp | 116874.10 | 6501.30 | 110372.80 |
| Total | 224019.05 | 15502.19 | 208516.86 |

Mean marker interval 0.901 µs.
Weight and prior-state floor 36.151 ms, 49.306 ms with repeated slice reads.
Expert workers spent 10644.5 µs on normalization and routing, 1282.3 µs on scheduling, 2521.0 µs on the first wave, 91314.1 µs on remaining waves and 10564.0 µs on output.

#### Writer stages at B1 after 32768

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 616.92 | 0.26 | 616.65 |
| MAMBA input | 247.71 | 653.18 | -405.47 |
| MAMBA mixer | 513.29 | 25.71 | 487.58 |
| MAMBA output | 65.94 | 279.55 | -213.61 |
| MAMBA TP and residual | 146.16 | 0.00 | 146.16 |
| ATTENTION norm and gather | 286.09 | 0.06 | 286.03 |
| ATTENTION input | 67.43 | 80.64 | -13.21 |
| ATTENTION mixer | 662.35 | 393.22 | 269.13 |
| ATTENTION output | 99.98 | 129.02 | -29.04 |
| ATTENTION TP and residual | 65.27 | 0.00 | 65.27 |
| MOE norm and gather | 431.02 | 0.24 | 430.78 |
| MOE selection | 220.21 | 61.85 | 158.36 |
| MOE expert projections | 1753.33 | 1854.72 | -101.39 |
| MOE TP and residual | 162.19 | 0.00 | 162.19 |
| head norm and gather | 14.72 | 0.01 | 14.71 |
| Vocabulary projection | 196.36 | 192.86 | 3.50 |
| Total | 5548.96 | 3671.34 | 1877.62 |

TP and residual include 17.28 µs to publish, 234.20 µs waiting, 42.90 µs to read contributions and 79.24 µs to add and store.

#### Decode B1 after 32768

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 1685.21 | 958.71 | 726.49 |
| ATTENTION.decode | 1224.12 | 602.94 | 621.17 |
| MOE.decode | 2604.81 | 1916.81 | 688.00 |
| vocabulary | 212.27 | 192.87 | 19.40 |
| Total | 5726.41 | 3671.34 | 2055.07 |

Mean marker interval 0.902 µs.

#### Writer stages at B16 after 32768

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 687.10 | 0.72 | 686.38 |
| MAMBA input | 650.46 | 653.18 | -2.73 |
| MAMBA mixer | 1608.21 | 391.41 | 1216.79 |
| MAMBA output | 65.89 | 279.55 | -213.66 |
| MAMBA TP and residual | 522.19 | 0.00 | 522.19 |
| ATTENTION norm and gather | 187.24 | 0.06 | 187.17 |
| ATTENTION input | 146.28 | 80.64 | 65.64 |
| ATTENTION mixer | 8321.10 | 6291.46 | 2029.65 |
| ATTENTION output | 51.32 | 129.02 | -77.71 |
| ATTENTION TP and residual | 151.38 | 0.00 | 151.38 |
| MOE norm and gather | 426.30 | 0.24 | 426.06 |
| MOE selection | 557.65 | 61.85 | 495.81 |
| MOE expert projections | 15306.12 | 12720.96 | 2585.16 |
| MOE TP and residual | 470.58 | 0.00 | 470.58 |
| head norm and gather | 40.37 | 0.01 | 40.36 |
| Vocabulary projection | 178.91 | 192.86 | -13.96 |
| Total | 29371.10 | 20801.98 | 8569.12 |

TP and residual include 23.87 µs to publish, 910.28 µs waiting, 131.08 µs to read contributions and 78.92 µs to add and store.

#### Decode B16 after 32768

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 3584.84 | 1324.87 | 2259.96 |
| ATTENTION.decode | 8894.88 | 6501.18 | 2393.70 |
| MOE.decode | 16798.90 | 12783.05 | 4015.85 |
| vocabulary | 220.51 | 192.87 | 27.64 |
| Total | 29499.13 | 20801.98 | 8697.15 |

Mean marker interval 0.913 µs.

#### Prefill 128 starting at 32768

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 3332.23 | 269.78 | 3062.45 |
| MAMBA.mixer | 2900.06 | 13.96 | 2886.10 |
| MAMBA.output | 3092.95 | 106.58 | 2986.37 |
| ATTENTION.input | 807.87 | 34.75 | 773.12 |
| ATTENTION.mixer | 8145.75 | 679.52 | 7466.23 |
| ATTENTION.output | 825.08 | 27.80 | 797.28 |
| vocabulary | 247.09 | 37.07 | 210.02 |
| MOE.expert_tp | 45446.60 | 812.66 | 44633.94 |
| Total | 64797.64 | 1982.13 | 62815.51 |

Mean marker interval 0.901 µs.
Weight and prior-state floor 32.588 ms, 33.485 ms with repeated slice reads.
Expert workers spent 1856.1 µs on normalization and routing, 915.8 µs on scheduling, 2388.1 µs on the first wave, 37285.5 µs on remaining waves and 1677.8 µs on output.

#### Prefill 256 starting at 32768

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 5479.07 | 539.55 | 4939.52 |
| MAMBA.mixer | 5260.79 | 27.91 | 5232.87 |
| MAMBA.output | 4786.74 | 213.16 | 4573.58 |
| ATTENTION.input | 1400.85 | 69.51 | 1331.34 |
| ATTENTION.mixer | 15100.85 | 1361.69 | 13739.16 |
| ATTENTION.output | 1342.17 | 55.61 | 1286.56 |
| vocabulary | 247.80 | 37.07 | 210.73 |
| MOE.expert_tp | 57356.69 | 1625.33 | 55731.36 |
| Total | 90974.96 | 3929.83 | 87045.13 |

Mean marker interval 0.901 µs.
Weight and prior-state floor 35.142 ms, 36.533 ms with repeated slice reads.
Expert workers spent 3385.3 µs on normalization and routing, 836.5 µs on scheduling, 2750.7 µs on the first wave, 47328.0 µs on remaining waves and 2680.6 µs on output.

#### Prefill 512 starting at 32768

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 9771.02 | 1079.11 | 8691.91 |
| MAMBA.mixer | 9986.35 | 55.83 | 9930.52 |
| MAMBA.output | 7457.84 | 426.31 | 7031.53 |
| ATTENTION.input | 2598.00 | 139.02 | 2458.99 |
| ATTENTION.mixer | 29324.97 | 2733.98 | 26591.00 |
| ATTENTION.output | 2165.25 | 111.21 | 2054.04 |
| vocabulary | 250.96 | 37.07 | 213.89 |
| MOE.expert_tp | 75905.59 | 3250.65 | 72654.94 |
| Total | 137459.98 | 7833.18 | 129626.80 |

Mean marker interval 0.901 µs.
Weight and prior-state floor 35.785 ms, 40.462 ms with repeated slice reads.
Expert workers spent 6441.9 µs on normalization and routing, 979.7 µs on scheduling, 2632.8 µs on the first wave, 60105.2 µs on remaining waves and 5327.1 µs on output.

#### Prefill 1024 starting at 32768

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 18362.82 | 2158.22 | 16204.60 |
| MAMBA.mixer | 19409.28 | 111.65 | 19297.63 |
| MAMBA.output | 12794.18 | 852.63 | 11941.55 |
| ATTENTION.input | 5002.21 | 278.03 | 4724.18 |
| ATTENTION.mixer | 48037.86 | 5510.32 | 42527.54 |
| ATTENTION.output | 3510.55 | 222.43 | 3288.12 |
| vocabulary | 251.30 | 37.07 | 214.23 |
| MOE.expert_tp | 117123.61 | 6501.30 | 110622.31 |
| Total | 224491.82 | 15671.65 | 208820.17 |

Mean marker interval 0.900 µs.
Weight and prior-state floor 36.234 ms, 49.464 ms with repeated slice reads.
Expert workers spent 10646.7 µs on normalization and routing, 1281.1 µs on scheduling, 2527.7 µs on the first wave, 91516.3 µs on remaining waves and 10658.6 µs on output.

#### Prefill 1024 starting at 130048

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 18365.42 | 2158.22 | 16207.20 |
| MAMBA.mixer | 19411.35 | 111.65 | 19299.69 |
| MAMBA.output | 12831.81 | 852.63 | 11979.18 |
| ATTENTION.input | 4997.08 | 278.03 | 4719.04 |
| ATTENTION.mixer | 163416.03 | 21609.67 | 141806.36 |
| ATTENTION.output | 5124.97 | 222.43 | 4902.55 |
| vocabulary | 251.07 | 37.07 | 214.00 |
| MOE.expert_tp | 116996.63 | 6501.30 | 110495.32 |
| Total | 341394.35 | 31771.00 | 309623.35 |

Mean marker interval 0.902 µs.
Weight and prior-state floor 36.394 ms, 49.755 ms with repeated slice reads.
Expert workers spent 10651.6 µs on normalization and routing, 1281.8 µs on scheduling, 2560.4 µs on the first wave, 91144.8 µs on remaining waves and 10681.1 µs on output.

#### Writer stages at B1 after 131072

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 615.83 | 0.26 | 615.57 |
| MAMBA input | 247.58 | 653.18 | -405.61 |
| MAMBA mixer | 514.56 | 25.71 | 488.85 |
| MAMBA output | 65.96 | 279.55 | -213.59 |
| MAMBA TP and residual | 145.88 | 0.00 | 145.88 |
| ATTENTION norm and gather | 249.56 | 0.06 | 249.49 |
| ATTENTION input | 99.09 | 80.64 | 18.45 |
| ATTENTION mixer | 2094.80 | 1572.86 | 521.94 |
| ATTENTION output | 100.74 | 129.02 | -28.28 |
| ATTENTION TP and residual | 60.93 | 0.00 | 60.93 |
| MOE norm and gather | 429.16 | 0.24 | 428.92 |
| MOE selection | 221.00 | 61.85 | 159.15 |
| MOE expert projections | 1755.81 | 1854.72 | -98.91 |
| MOE TP and residual | 161.71 | 0.00 | 161.71 |
| head norm and gather | 15.28 | 0.01 | 15.27 |
| Vocabulary projection | 197.72 | 192.86 | 4.86 |
| Total | 6975.61 | 4850.99 | 2124.62 |

TP and residual include 17.30 µs to publish, 229.26 µs waiting, 42.80 µs to read contributions and 79.16 µs to add and store.

#### Decode B1 after 131072

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 1684.99 | 958.71 | 726.28 |
| ATTENTION.decode | 2648.21 | 1782.59 | 865.62 |
| MOE.decode | 2605.50 | 1916.81 | 688.69 |
| vocabulary | 214.13 | 192.87 | 21.25 |
| Total | 7152.83 | 4850.99 | 2301.84 |

Mean marker interval 0.906 µs.

#### Writer stages at B16 after 131072

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 687.12 | 0.72 | 686.40 |
| MAMBA input | 649.88 | 653.18 | -3.31 |
| MAMBA mixer | 1607.06 | 391.41 | 1215.64 |
| MAMBA output | 65.91 | 279.55 | -213.65 |
| MAMBA TP and residual | 524.28 | 0.00 | 524.28 |
| ATTENTION norm and gather | 187.14 | 0.06 | 187.07 |
| ATTENTION input | 142.91 | 80.64 | 62.27 |
| ATTENTION mixer | 31400.41 | 25165.82 | 6234.58 |
| ATTENTION output | 51.16 | 129.02 | -77.86 |
| ATTENTION TP and residual | 392.26 | 0.00 | 392.26 |
| MOE norm and gather | 425.56 | 0.24 | 425.32 |
| MOE selection | 560.61 | 61.85 | 498.77 |
| MOE expert projections | 14658.58 | 12186.72 | 2471.86 |
| MOE TP and residual | 458.39 | 0.00 | 458.39 |
| head norm and gather | 39.35 | 0.01 | 39.34 |
| Vocabulary projection | 179.48 | 192.86 | -13.38 |
| Total | 52030.09 | 39142.11 | 12887.99 |

TP and residual include 22.33 µs to publish, 1141.98 µs waiting, 131.46 µs to read contributions and 79.16 µs to add and store.

#### Decode B16 after 131072

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 3585.39 | 1324.87 | 2260.51 |
| ATTENTION.decode | 32211.48 | 25375.55 | 6835.93 |
| MOE.decode | 16141.48 | 12248.81 | 3892.67 |
| vocabulary | 220.14 | 192.87 | 27.26 |
| Total | 52158.48 | 39142.11 | 13016.38 |

Mean marker interval 0.905 µs.

#### Prefill 128 starting at 131072

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 3333.45 | 269.78 | 3063.67 |
| MAMBA.mixer | 2899.79 | 13.96 | 2885.83 |
| MAMBA.output | 3090.72 | 106.58 | 2984.14 |
| ATTENTION.input | 804.75 | 34.75 | 770.00 |
| ATTENTION.mixer | 26775.08 | 2713.12 | 24061.96 |
| ATTENTION.output | 836.05 | 27.80 | 808.25 |
| vocabulary | 252.65 | 37.07 | 215.58 |
| MOE.expert_tp | 44191.47 | 812.66 | 43378.81 |
| Total | 82183.97 | 4015.73 | 78168.24 |

Mean marker interval 0.900 µs.
Weight and prior-state floor 32.125 ms, 33.193 ms with repeated slice reads.
Expert workers spent 1859.6 µs on normalization and routing, 911.6 µs on scheduling, 2395.9 µs on the first wave, 35938.0 µs on remaining waves and 1687.6 µs on output.

#### Prefill 256 starting at 131072

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 5480.21 | 539.55 | 4940.65 |
| MAMBA.mixer | 5259.36 | 27.91 | 5231.45 |
| MAMBA.output | 4799.72 | 213.16 | 4586.57 |
| ATTENTION.input | 1399.33 | 69.51 | 1329.82 |
| ATTENTION.mixer | 50387.38 | 5428.90 | 44958.49 |
| ATTENTION.output | 1871.05 | 55.61 | 1815.44 |
| vocabulary | 244.44 | 37.07 | 207.36 |
| MOE.expert_tp | 55896.54 | 1625.33 | 54271.22 |
| Total | 125338.02 | 7997.03 | 117340.99 |

Mean marker interval 0.900 µs.
Weight and prior-state floor 34.770 ms, 36.529 ms with repeated slice reads.
Expert workers spent 3378.5 µs on normalization and routing, 836.5 µs on scheduling, 2735.1 µs on the first wave, 45804.8 µs on remaining waves and 2660.3 µs on output.

#### Prefill 512 starting at 131072

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 9770.38 | 1079.11 | 8691.27 |
| MAMBA.mixer | 9982.85 | 55.83 | 9927.02 |
| MAMBA.output | 7445.27 | 426.31 | 7018.95 |
| ATTENTION.input | 2598.17 | 139.02 | 2459.16 |
| ATTENTION.mixer | 99931.01 | 10868.38 | 89062.62 |
| ATTENTION.output | 2965.45 | 111.21 | 2854.24 |
| vocabulary | 252.51 | 37.07 | 215.44 |
| MOE.expert_tp | 75795.66 | 3250.65 | 72545.01 |
| Total | 208741.30 | 15967.59 | 192773.72 |

Mean marker interval 0.899 µs.
Weight and prior-state floor 35.856 ms, 40.936 ms with repeated slice reads.
Expert workers spent 6424.0 µs on normalization and routing, 979.8 µs on scheduling, 2646.0 µs on the first wave, 59999.2 µs on remaining waves and 5390.0 µs on output.

#### Prefill 1024 starting at 131072

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 18368.50 | 2158.22 | 16210.28 |
| MAMBA.mixer | 19409.95 | 111.65 | 19298.29 |
| MAMBA.output | 12888.57 | 852.63 | 12035.94 |
| ATTENTION.input | 5000.43 | 278.03 | 4722.40 |
| ATTENTION.mixer | 163788.33 | 21779.14 | 142009.19 |
| ATTENTION.output | 5377.74 | 222.43 | 5155.31 |
| vocabulary | 250.57 | 37.07 | 213.50 |
| MOE.expert_tp | 117396.09 | 6501.30 | 110894.79 |
| Total | 342480.18 | 31940.47 | 310539.71 |

Mean marker interval 0.900 µs.
Weight and prior-state floor 36.668 ms, 50.120 ms with repeated slice reads.
Expert workers spent 10657.0 µs on normalization and routing, 1282.2 µs on scheduling, 2592.3 µs on the first wave, 91336.0 µs on remaining waves and 10740.4 µs on output.

#### Prefill 1024 starting at 1047552

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 18362.13 | 2158.22 | 16203.91 |
| MAMBA.mixer | 19408.72 | 111.65 | 19297.07 |
| MAMBA.output | 26220.65 | 852.63 | 25368.02 |
| ATTENTION.input | 4991.41 | 278.03 | 4713.38 |
| ATTENTION.mixer | 1213687.33 | 173451.95 | 1040235.38 |
| ATTENTION.output | 231923.63 | 222.43 | 231701.21 |
| vocabulary | 247.98 | 37.07 | 210.91 |
| MOE.expert_tp | 141983.30 | 6501.30 | 135482.00 |
| Total | 1656825.16 | 183613.28 | 1473211.88 |

Mean marker interval 0.901 µs.
Weight and prior-state floor 42.636 ms, 56.088 ms with repeated slice reads.
Expert workers spent 10655.2 µs on normalization and routing, 1281.7 µs on scheduling, 2538.6 µs on the first wave, 87539.4 µs on remaining waves and 49410.2 µs on output.

#### Writer stages at B1 after 1048576

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 618.23 | 0.26 | 617.97 |
| MAMBA input | 245.15 | 653.18 | -408.03 |
| MAMBA mixer | 515.46 | 25.71 | 489.75 |
| MAMBA output | 65.91 | 279.55 | -213.64 |
| MAMBA TP and residual | 148.27 | 0.00 | 148.27 |
| ATTENTION norm and gather | 359.63 | 0.06 | 359.56 |
| ATTENTION input | 225.13 | 80.64 | 144.49 |
| ATTENTION mixer | 15431.76 | 12582.91 | 2848.84 |
| ATTENTION output | 100.29 | 129.02 | -28.73 |
| ATTENTION TP and residual | 139.05 | 0.00 | 139.05 |
| MOE norm and gather | 430.25 | 0.24 | 430.01 |
| MOE selection | 218.83 | 61.85 | 156.98 |
| MOE expert projections | 1758.33 | 1854.72 | -96.39 |
| MOE TP and residual | 164.71 | 0.00 | 164.71 |
| head norm and gather | 14.83 | 0.01 | 14.82 |
| Vocabulary projection | 198.49 | 192.86 | 5.63 |
| Total | 20634.31 | 15861.03 | 4773.28 |

TP and residual include 17.38 µs to publish, 312.29 µs waiting, 43.02 µs to read contributions and 79.33 µs to add and store.

#### Decode B1 after 1048576

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 1688.46 | 958.71 | 729.75 |
| ATTENTION.decode | 16298.99 | 12792.64 | 3506.35 |
| MOE.decode | 2610.27 | 1916.81 | 693.46 |
| vocabulary | 214.58 | 192.87 | 21.70 |
| Total | 20812.29 | 15861.03 | 4951.26 |

Mean marker interval 0.900 µs.

#### Writer stages at B16 after 1048576

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 687.29 | 0.72 | 686.56 |
| MAMBA input | 649.06 | 653.18 | -4.13 |
| MAMBA mixer | 1607.17 | 391.41 | 1215.76 |
| MAMBA output | 65.90 | 279.55 | -213.66 |
| MAMBA TP and residual | 602.23 | 0.00 | 602.23 |
| ATTENTION norm and gather | 187.39 | 0.06 | 187.33 |
| ATTENTION input | 202.97 | 80.64 | 122.33 |
| ATTENTION mixer | 244940.36 | 201326.59 | 43613.77 |
| ATTENTION output | 51.11 | 129.02 | -77.92 |
| ATTENTION TP and residual | 14824.45 | 0.00 | 14824.45 |
| MOE norm and gather | 426.33 | 0.24 | 426.09 |
| MOE selection | 555.07 | 61.85 | 493.23 |
| MOE expert projections | 11887.78 | 10100.16 | 1787.62 |
| MOE TP and residual | 592.05 | 0.00 | 592.05 |
| head norm and gather | 38.04 | 0.01 | 38.03 |
| Vocabulary projection | 177.38 | 192.86 | -15.49 |
| Total | 277494.58 | 213216.32 | 64278.26 |

TP and residual include 22.10 µs to publish, 15780.23 µs waiting, 137.42 µs to read contributions and 78.98 µs to add and store.

#### Decode B16 after 1048576

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 3662.90 | 1324.87 | 2338.02 |
| ATTENTION.decode | 260244.05 | 201536.32 | 58707.73 |
| MOE.decode | 13499.67 | 10162.25 | 3337.42 |
| vocabulary | 216.71 | 192.87 | 23.83 |
| Total | 277623.32 | 213216.32 | 64407.00 |

Mean marker interval 0.904 µs.

#### Prefill 128 starting at 1047552

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 3331.75 | 269.78 | 3061.97 |
| MAMBA.mixer | 2899.10 | 13.96 | 2885.14 |
| MAMBA.output | 3076.34 | 106.58 | 2969.77 |
| ATTENTION.input | 803.97 | 34.75 | 769.21 |
| ATTENTION.mixer | 200581.88 | 21672.23 | 178909.66 |
| ATTENTION.output | 2015.65 | 27.80 | 1987.85 |
| vocabulary | 250.66 | 37.07 | 213.59 |
| MOE.expert_tp | 41350.60 | 812.66 | 40537.93 |
| Total | 254309.95 | 22974.83 | 231335.12 |

Mean marker interval 0.902 µs.
Weight and prior-state floor 38.576 ms, 40.481 ms with repeated slice reads.
Expert workers spent 1850.6 µs on normalization and routing, 976.2 µs on scheduling, 2258.7 µs on the first wave, 33364.3 µs on remaining waves and 1633.8 µs on output.

#### Prefill 256 starting at 1047552

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 5472.59 | 539.55 | 4933.03 |
| MAMBA.mixer | 5259.81 | 27.91 | 5231.90 |
| MAMBA.output | 4860.34 | 213.16 | 4647.18 |
| ATTENTION.input | 1398.23 | 69.51 | 1328.72 |
| ATTENTION.mixer | 370774.68 | 43347.10 | 327427.58 |
| ATTENTION.output | 5676.29 | 55.61 | 5620.68 |
| vocabulary | 239.95 | 37.07 | 202.88 |
| MOE.expert_tp | 51110.55 | 1625.33 | 49485.22 |
| Total | 444792.43 | 45915.24 | 398877.20 |

Mean marker interval 0.900 µs.
Weight and prior-state floor 41.282 ms, 43.545 ms with repeated slice reads.
Expert workers spent 3370.4 µs on normalization and routing, 836.3 µs on scheduling, 2638.1 µs on the first wave, 40900.7 µs on remaining waves and 2968.4 µs on output.

#### Prefill 512 starting at 1047552

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 9765.05 | 1079.11 | 8685.94 |
| MAMBA.mixer | 9983.88 | 55.83 | 9928.05 |
| MAMBA.output | 7693.91 | 426.31 | 7267.60 |
| ATTENTION.input | 2602.25 | 139.02 | 2463.24 |
| ATTENTION.mixer | 740031.27 | 86704.79 | 653326.48 |
| ATTENTION.output | 13069.19 | 111.21 | 12957.98 |
| vocabulary | 247.18 | 37.07 | 210.11 |
| MOE.expert_tp | 72444.54 | 3250.65 | 69193.89 |
| Total | 855837.27 | 91803.99 | 764033.28 |

Mean marker interval 0.900 µs.
Weight and prior-state floor 41.995 ms, 47.857 ms with repeated slice reads.
Expert workers spent 6409.9 µs on normalization and routing, 979.7 µs on scheduling, 2593.6 µs on the first wave, 56001.8 µs on remaining waves and 5747.0 µs on output.

#### Prefill 1024 starting at 1047552

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 18363.70 | 2158.22 | 16205.48 |
| MAMBA.mixer | 19408.91 | 111.65 | 19297.26 |
| MAMBA.output | 24369.83 | 852.63 | 23517.20 |
| ATTENTION.input | 4997.18 | 278.03 | 4719.14 |
| ATTENTION.mixer | 1213672.89 | 173451.95 | 1040220.95 |
| ATTENTION.output | 174229.02 | 222.43 | 174006.59 |
| vocabulary | 247.84 | 37.07 | 210.77 |
| MOE.expert_tp | 137921.44 | 6501.30 | 131420.14 |
| Total | 1593210.82 | 183613.28 | 1409597.54 |

Mean marker interval 0.903 µs.
Weight and prior-state floor 42.636 ms, 56.088 ms with repeated slice reads.
Expert workers spent 10640.6 µs on normalization and routing, 1282.5 µs on scheduling, 2532.7 µs on the first wave, 87536.2 µs on remaining waves and 44069.2 µs on output.

#### Prefill 4096 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 73462.93 | 8632.88 | 64830.05 |
| MAMBA.mixer | 77643.88 | 446.62 | 77197.26 |
| MAMBA.output | 58112.81 | 3410.52 | 54702.29 |
| ATTENTION.input | 19995.43 | 1112.13 | 18883.30 |
| ATTENTION.mixer | 42608.93 | 1366.33 | 41242.61 |
| ATTENTION.output | 15503.24 | 889.70 | 14613.54 |
| vocabulary | 249.75 | 37.07 | 212.68 |
| MOE.expert_tp | 484085.85 | 26005.21 | 458080.64 |
| Total | 771662.81 | 41900.45 | 729762.36 |

Mean marker interval 0.902 µs.

#### Prefill 32768 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 587730.64 | 69063.03 | 518667.61 |
| MAMBA.mixer | 621165.41 | 3572.93 | 617592.48 |
| MAMBA.output | 417549.44 | 27284.16 | 390265.28 |
| ATTENTION.input | 159977.46 | 8897.01 | 151080.45 |
| ATTENTION.mixer | 913305.28 | 86851.75 | 826453.53 |
| ATTENTION.output | 113624.71 | 7117.61 | 106507.10 |
| vocabulary | 252.40 | 37.07 | 215.33 |
| MOE.expert_tp | 3763703.89 | 208041.72 | 3555662.17 |
| Total | 6577309.23 | 410865.26 | 6166443.97 |

Mean marker interval 0.901 µs.

#### Prefill 131072 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 2350906.56 | 276252.11 | 2074654.45 |
| MAMBA.mixer | 2484668.43 | 14291.70 | 2470376.72 |
| MAMBA.output | 1657352.20 | 109136.64 | 1548215.56 |
| ATTENTION.input | 639943.98 | 35588.03 | 604355.95 |
| ATTENTION.mixer | 11099276.53 | 1388611.19 | 9710665.34 |
| ATTENTION.output | 536390.19 | 28470.43 | 507919.76 |
| vocabulary | 251.54 | 37.07 | 214.47 |
| MOE.expert_tp | 15009654.46 | 832166.86 | 14177487.60 |
| Total | 33778443.89 | 2684554.04 | 31093889.85 |

Mean marker interval 0.901 µs.

#### Prefill 1048576 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 18805518.79 | 2210016.91 | 16595501.89 |
| MAMBA.mixer | 19875329.71 | 114333.62 | 19760996.09 |
| MAMBA.output | 20707423.26 | 873093.10 | 19834330.16 |
| ATTENTION.input | 5116368.48 | 284704.27 | 4831664.20 |
| ATTENTION.mixer | 631854417.65 | 88852135.94 | 543002281.71 |
| ATTENTION.output | 70646180.27 | 227763.42 | 70418416.85 |
| vocabulary | 246.74 | 37.07 | 209.67 |
| MOE.expert_tp | 133520769.97 | 6657334.88 | 126863435.08 |
| Total | 900526254.87 | 99219419.20 | 801306835.66 |

Mean marker interval 0.901 µs.

## Independent profile through 32768

Snapshot 20261228-133007 on 6b99aafd2d2 uses the same benchmark token IDs as the full sweep, with the [independent 128/128 trial](6b99aafd2d2-http.md#repeating-the-single-user-point) for the served prompt profile. Times in this section are supplementary repeatability measurements. Prefill at 4096 and 32768 projects each full chunk. The primary grid above also timed full prompts with a single head.

From the checkout root use the following commands, where D is the 132111 serving directory and R is the physical run directory printed by the device runner.

```bash
M=models/autoports/nemotron_cascade
mod=models.autoports.nemotron_cascade
TT_METAL_TRACE_ALLOC_TRACKING=1 PYTHONFAULTHANDLER=1 python "$M/job.py" --rev 6b99aafd2d2 --timeout 420 --idle 315 -- python -u -m "$mod.tt.context_sweep" --tokens /tmp/cascade-reference/bench-context.pt --length 32768 --mhz 1350 --detail --breakdown --reps 5 --point "$D/point.jsonl"
python -m "$mod.serving.summary" "$D/point.jsonl" --point-log "$R/job.log"
python -m "$mod.results" speed "$R/job.log" --trial
```

| Prefix | Batch | Routed experts summed over layers | Bytes per chip | DRAM ms | Step ms | Gap ms | DRAM utilization |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 1 | 138 | 1703564160 | 3.3273 | 5.2160 | 1.8887 | 63.79% |
| 4096 | 16 | 1294 | 8234595840 | 16.0832 | 23.5584 | 7.4752 | 68.27% |
| 32768 | 1 | 138 | 1879724928 | 3.6713 | 5.7664 | 2.0951 | 63.67% |
| 32768 | 16 | 1216 | 10650613248 | 20.8020 | 29.6209 | 8.8189 | 70.23% |

| Tokens | Projection | FPU s | Elapsed s | Gap s | Tokens/s | FPU utilization |
|---|---:|---:|---:|---:|---:|---:|
| 128 | single head | 0.001304 | 0.052477 | 0.051172 | 2439.18 | 2.49% |
| 4096 | head per chunk | 0.041900 | 0.769436 | 0.727535 | 5323.38 | 5.45% |
| 32768 | head per chunk | 0.410865 | 6.748435 | 6.337570 | 4855.64 | 6.09% |

The useful FPU figures above exclude correction products. Including those products gives the following costs before packing and scheduling losses.


| Tokens | Tile products | FPU s with splits | Extra s | FPU incl. splits |
|---|---:|---:|---:|---:|
| 128 | 6515968 | 0.002808 | 0.001504 | 5.35% |
| 4096 | 287277056 | 0.123810 | 0.081909 | 16.09% |
| 32768 | 3002257408 | 1.293902 | 0.883037 | 19.17% |

| Decode | Stage | Measured µs | Floor µs | Gap µs |
|---|---:|---:|---:|---:|
| B1 at 4096 | MAMBA.decode | 1684.75 | 958.71 | 726.04 |
| B1 at 4096 | ATTENTION.decode | 695.16 | 258.88 | 436.28 |
| B1 at 4096 | MOE.decode | 2603.98 | 1916.81 | 687.17 |
| B1 at 4096 | vocabulary | 210.78 | 192.87 | 17.91 |
| B16 at 4096 | MAMBA.decode | 3600.86 | 1324.87 | 2275.99 |
| B16 at 4096 | ATTENTION.decode | 1940.24 | 996.16 | 944.08 |
| B16 at 4096 | MOE.decode | 17761.32 | 13569.29 | 4192.03 |
| B16 at 4096 | vocabulary | 224.11 | 192.87 | 31.23 |
| B1 at 32768 | MAMBA.decode | 1691.88 | 958.71 | 733.17 |
| B1 at 32768 | ATTENTION.decode | 1238.55 | 602.94 | 635.61 |
| B1 at 32768 | MOE.decode | 2607.93 | 1916.81 | 691.12 |
| B1 at 32768 | vocabulary | 212.62 | 192.87 | 19.74 |
| B16 at 32768 | MAMBA.decode | 3591.56 | 1324.87 | 2266.68 |
| B16 at 32768 | ATTENTION.decode | 8884.96 | 6501.18 | 2383.77 |
| B16 at 32768 | MOE.decode | 16809.74 | 12783.05 | 4026.69 |
| B16 at 32768 | vocabulary | 221.52 | 192.87 | 28.65 |

| Prompt | Stage | Measured µs | Floor µs | Gap µs |
|---|---:|---:|---:|---:|
| 128 | MAMBA.input | 2166.85 | 269.78 | 1897.07 |
| 128 | MAMBA.mixer | 2897.98 | 13.96 | 2884.02 |
| 128 | MAMBA.output | 2641.77 | 106.58 | 2535.19 |
| 128 | ATTENTION.input | 803.88 | 34.75 | 769.12 |
| 128 | ATTENTION.mixer | 296.88 | 1.65 | 295.22 |
| 128 | ATTENTION.output | 826.02 | 27.80 | 798.21 |
| 128 | vocabulary | 247.00 | 37.07 | 209.93 |
| 128 | MOE.expert_tp | 39466.91 | 812.66 | 38654.25 |
