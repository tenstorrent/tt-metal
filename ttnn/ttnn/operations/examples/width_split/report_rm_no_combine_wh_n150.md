# width_split — Layout::ROW_MAJOR → TILE conversion, no combine: k column groups per tile-row

box=bgd-lab-22-special-adamjanovic-for-reservation-180289  arch=WH_B0  grid=8x8  clock=unknown MHz  N=3 (median)  kernel-iters=1 (per-launch latency)  date=2026-12-01

Interleaved DRAM ROW_MAJOR bf16 [32 R_t, W] in, interleaved DRAM TILE out. k = 1: whole tile-rows per Tensix core; k > 1: each tile-row split into k column groups (pieces of 2W/k bytes per stick). ns per k (helper defaults); best = fastest k and its speedup over k = 1. trim = the tilize helper with NoReconfigure + InitOnly (no reconfig after compute_kernel_hw_startup, no trailing uninit), re-measured interleaved against the default at k = 1 and at the best k.

| R_t | W | stick B | k=1 | k=2 | k=4 | k=8 | k=16 | k=32 | k=64 | best k | trim at k=1: default -> trimmed ns | trim at best k | k=1 default -> best k trimmed |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|
| 1 | 64 | 128 | 2858 | 2882 |  |  |  |  |  | k=1 (1.00x, 128 B pieces, 1 Tensix cores) | 2865 -> 3038 (0.94x) | 2859 -> 2879 (0.99x) | 1.00x |
| 1 | 128 | 256 | 3264 | 2949 | 2932 |  |  |  |  | k=4 (1.11x, 64 B pieces, 4 Tensix cores) | 3274 -> 3242 (1.01x) | 3015 -> 2909 (1.04x) | 1.13x |
| 1 | 256 | 512 | 3884 | 3331 | 3007 | 2920 |  |  |  | k=8 (1.33x, 64 B pieces, 8 Tensix cores) | 3899 -> 3886 (1.00x) | 2911 -> 3034 (0.96x) | 1.29x |
| 1 | 512 | 1024 | 4938 | 3962 | 3499 | 3056 | 3013 |  |  | k=16 (1.64x, 64 B pieces, 16 Tensix cores) | 4959 -> 4923 (1.01x) | 3071 -> 3046 (1.01x) | 1.63x |
| 1 | 2048 | 4096 | 10818 | 8024 | 5302 | 4436 | 4254 | 3773 | 3756 | k=64 (2.88x, 64 B pieces, 64 Tensix cores) | 10858 -> 10810 (1.00x) | 3737 -> 3725 (1.00x) | 2.91x |
| 1 | 8192 | 16384 | 29847 | 17415 | 11581 | 9846 | 8918 | 8671 | 8134 | k=64 (3.67x, 256 B pieces, 64 Tensix cores) | 30169 -> 29896 (1.01x) | 8159 -> 8087 (1.01x) | 3.73x |
| 2 | 64 | 128 | 3095 | 2890 |  |  |  |  |  | k=2 (1.07x, 64 B pieces, 4 Tensix cores) | 2936 -> 3025 (0.97x) | 2993 -> 2899 (1.03x) | 1.01x |
| 2 | 128 | 256 | 3418 | 2997 | 2921 |  |  |  |  | k=4 (1.17x, 64 B pieces, 8 Tensix cores) | 3397 -> 3409 (1.00x) | 2944 -> 3068 (0.96x) | 1.11x |
| 2 | 256 | 512 | 4030 | 3434 | 3145 | 3026 |  |  |  | k=8 (1.33x, 64 B pieces, 16 Tensix cores) | 3930 -> 4171 (0.94x) | 3062 -> 2990 (1.02x) | 1.31x |
| 2 | 1024 | 2048 | 8135 | 5161 | 4381 | 4173 | 3819 | 3529 |  | k=32 (2.31x, 64 B pieces, 64 Tensix cores) | 8066 -> 8110 (0.99x) | 3675 -> 3570 (1.03x) | 2.26x |
| 4 | 64 | 128 | 3012 | 2923 |  |  |  |  |  | k=2 (1.03x, 64 B pieces, 8 Tensix cores) | 3002 -> 3101 (0.97x) | 3018 -> 3018 (1.00x) | 0.99x |
| 4 | 256 | 512 | 4110 | 3600 | 3310 | 3205 |  |  |  | k=8 (1.28x, 64 B pieces, 32 Tensix cores) | 4124 -> 4087 (1.01x) | 3299 -> 3235 (1.02x) | 1.27x |
| 4 | 2048 | 4096 | 11506 | 9746 | 8400 | 8541 | 8213 |  |  | k=16 (1.40x, 256 B pieces, 64 Tensix cores) | 11360 -> 11624 (0.98x) | 8239 -> 8448 (0.98x) | 1.34x |
| 16 | 128 | 256 | 4244 | 3797 | 3678 |  |  |  |  | k=4 (1.15x, 64 B pieces, 64 Tensix cores) | 4126 -> 4129 (1.00x) | 3659 -> 3638 (1.01x) | 1.13x |
| 16 | 512 | 1024 | 8418 | 8431 | 8498 |  |  |  |  | k=1 (1.00x, 1024 B pieces, 16 Tensix cores) | 8432 -> 8185 (1.03x) | 8270 -> 8495 (0.97x) | 0.99x |
| 16 | 2048 | 4096 | 24217 | 25410 | 24463 |  |  |  |  | k=1 (1.00x, 4096 B pieces, 16 Tensix cores) | 23625 -> 23776 (0.99x) | 23780 -> 23494 (1.01x) | 1.01x |
| 47 | 256 | 512 | 10081 |  |  |  |  |  |  | k=1 (1.00x, 512 B pieces, 47 Tensix cores) | 10025 -> 10250 (0.98x) | 10193 -> 9969 (1.02x) | 1.01x |
| 64 | 256 | 512 | 13534 | 13991 | 12858 | 18736 |  |  |  | k=4 (1.05x, 128 B pieces, 64 Tensix cores) | 13811 -> 14006 (0.99x) | 12971 -> 12809 (1.01x) | 1.08x |
| 64 | 2048 | 4096 | 89904 | 88451 | 85155 | 85191 | 88757 | 99322 | 135509 | k=4 (1.06x, 1024 B pieces, 64 Tensix cores) | 89663 -> 89056 (1.01x) | 85619 -> 86560 (0.99x) | 1.04x |
