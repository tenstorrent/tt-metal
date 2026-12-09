Arm: fp32_dest_acc_en on 47 blocks, 47 fp32 calls of the ring SDPA, (q, k) chunks ran [128, 512] (the model's own [256, 512]), refused: [256, 512]: TT_THROW @ /home/smarton/fasth3/data/builds/f1d42f712847/tt_metal/impl/program/program.cpp:2716: tt::exception | info: | Statically allocated circular buffers on core range [0-0 - 10-9] grow to 1712128 B which is beyond max L1 size of 1572864 B

| item | base arm O (task 1577) | fp32 arm | fp32 / base | authors' block |
| --- | --- | --- | --- | --- |
| hidden-in | 0.58 % | 0.58 % | - | - |
| block 00 | 2.14 % | 1.45 % | 0.68 | 0 |
| block 01 | 1.51 % | 1.21 % | 0.80 | 1 |
| block 02 | 1.87 % | 1.81 % | 0.97 | 2 |
| block 03 | 2.00 % | 2.00 % | 1.00 | 3 |
| block 04 | 2.03 % | 2.12 % | 1.04 | 4 |
| block 05 | 2.01 % | 2.19 % | 1.09 | 5 |
| block 06 | 1.98 % | 2.18 % | 1.10 | 7 |
| block 07 | 1.96 % | 2.18 % | 1.11 | 8 |
| block 08 | 1.94 % | 2.16 % | 1.11 | 9 |
| block 09 | 1.92 % | 2.12 % | 1.10 | 10 |
| block 10 | 1.91 % | 2.10 % | 1.10 | 11 |
| block 11 | 1.91 % | 2.06 % | 1.08 | 12 |
| block 12 | 1.92 % | 2.06 % | 1.07 | 13 |
| block 13 | 1.93 % | 2.05 % | 1.06 | 14 |
| block 14 | 1.94 % | 2.03 % | 1.05 | 15 |
| block 15 | 1.97 % | 2.03 % | 1.03 | 16 |
| block 16 | 1.99 % | 2.02 % | 1.01 | 17 |
| block 17 | 2.95 % | 2.26 % | 0.77 | 18 |
| block 18 | 2.92 % | 2.27 % | 0.78 | 19 |
| block 19 | 2.80 % | 2.28 % | 0.82 | 20 |
| block 20 **(pass line)** | 3.14 % | 2.35 % | 0.75 | 23 |
| block 21 | 3.31 % | 2.44 % | 0.74 | 24 |
| block 22 | 3.69 % | 2.68 % | 0.73 | 25 |
| block 23 | 4.01 % | 2.82 % | 0.70 | 26 |
| block 24 | 5.09 % | 3.45 % | 0.68 | 27 |
| block 25 | 5.96 % | 3.84 % | 0.65 | 28 |
| block 26 | 7.33 % | 4.66 % | 0.64 | 29 |
| block 27 | 10.21 % | 6.35 % | 0.62 | 30 |
| block 28 | 13.25 % | 8.27 % | 0.62 | 31 |
| block 29 | 17.08 % | 10.89 % | 0.64 | 32 |
| block 30 **(pass line)** | 20.74 % | 13.58 % | 0.65 | 33 |
| block 31 | 24.30 % | 16.36 % | 0.67 | 34 |
| block 32 | 26.56 % | 18.35 % | 0.69 | 35 |
| block 33 | 25.31 % | 20.83 % | 0.82 | 36 |
| block 34 | 27.59 % | 22.88 % | 0.83 | 37 |
| block 35 | 31.43 % | 25.47 % | 0.81 | 38 |
| block 36 | 34.50 % | 27.67 % | 0.80 | 39 |
| block 37 | 37.85 % | 30.33 % | 0.80 | 40 |
| block 38 **(pass line)** | 39.24 % | 31.52 % | 0.80 | 41 |
| block 39 | 39.62 % | 32.08 % | 0.81 | 42 |
| block 40 | 38.89 % | 30.59 % | 0.79 | 43 |
| block 41 | 33.38 % | 26.24 % | 0.79 | 44 |
| block 42 | 30.95 % | 24.04 % | 0.78 | 45 |
| block 43 | 30.30 % | 23.02 % | 0.76 | 46 |
| block 44 | 28.95 % | 21.55 % | 0.74 | 47 |
| block 45 | 25.66 % | 18.06 % | 0.70 | 48 |
| block 46 | 20.06 % | 13.91 % | 0.69 | 49 |
| forward-0 velocity (video) | 9.60 % | 6.25 % | 0.65 | - |
| forward-0 velocity (audio) | 6.13 % | 6.23 % | 1.02 | - |

- forward-0 velocity <= 4.13 %: 6.25 %: NOT met
- block 20 < 3.1 %: 2.35 %: met
- block 30 < 20.7 %: 13.58 %: met
- block 38 < 39.2 %: 31.52 %: met

PASS LINE: FAIL
