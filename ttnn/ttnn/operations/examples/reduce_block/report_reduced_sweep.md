# Reduce-block: accumulate_via_add/reduce_tile ratio vs REDUCED tiles-per-output (one output) — vs 1-D

box=bh-50-special-adamjanovic-for-reservation-188663  arch=BH  grid=11x10=110 Tensix cores  1350 MHz  cores=1  N=5 (median)  kernel-iters=200  fp32 accum
Each config reduces R tiles into ONE output tile. row=(1,R), col=(R,1), scalar=2-D (Ht,Wt) with Ht*Wt=R. '1-D ref' is the reduce_accumulate single-output number at the same R (this board, its `report.md`).

### dim = row

| reduced R | reduce_tile ns | acc_via_add ns | ratio (2-D) | ratio (1-D ref) | reduce_tile 1-D ref |
|---:|---:|---:|---:|---:|---:|
| 1 | 230 | 396 | 0.58× | 0.50× | 230 |
| 2 | 271 | 374 | 0.72× | 0.60× | 271 |
| 4 | 347 | 389 | 0.89× | 0.74× | 347 |
| 8 | 490 | 429 | 1.14× | 0.96× | 490 |
| 16 | 780 | 500 | 1.56× | 1.34× | 780 |
| 32 | 1361 | 641 | 2.12× | 1.88× | 1361 |

### dim = col

| reduced R | reduce_tile ns | acc_via_add ns | ratio (2-D) | ratio (1-D ref) | reduce_tile 1-D ref |
|---:|---:|---:|---:|---:|---:|
| 1 | 230 | 355 | 0.65× | 0.54× | 230 |
| 2 | 295 | 334 | 0.88× | 0.71× | 295 |
| 4 | 421 | 352 | 1.20× | 0.98× | 421 |
| 8 | 664 | 389 | 1.71× | 1.41× | 664 |
| 16 | 1154 | 463 | 2.49× | 2.13× | 1154 |
| 32 | 2135 | 604 | 3.54× | 3.12× | 2134 |

### dim = scalar

| reduced R | reduce_tile ns | acc_via_add ns | ratio (2-D) | ratio (1-D ref) | reduce_tile 1-D ref |
|---:|---:|---:|---:|---:|---:|
| 1  (1×1) | 275 | 466 | 0.59× | 0.51× | 275 |
| 2  (1×2) | 374 | 445 | 0.84× | 0.71× | 374 |
| 4  (2×2) | 573 | 463 | 1.24× | 1.04× | 566 |
| 8  (2×4) | 958 | 500 | 1.92× | 1.63× | 951 |
| 16  (4×4) | 1728 | 574 | 3.01× | 2.63× | 1721 |
| 32  (4×8) | 3269 | 715 | 4.57× | 4.09× | 3262 |

## Linearity — a MULTI-output block ≈ out_tiles × the single-output cost (reduced=8, out_tiles=4)

| dim | block (Ht×Wt×NC) | total ns | ÷ out_tiles | single-output ns (R=8) |
|---|---|---:|---:|---:|
| row | 4×8×1 | 1317 | 329 | 429 |
| col | 8×4×1 | 1156 | 289 | 389 |
| scalar | 2×4×4 | 1602 | 401 | 500 |

Consistency: row/col one-output configs are byte-identical to the 1-D example (same tensor + kernel), so fast×(2-D) should match fast×(1-D ref); scalar uses a 2-D arrangement, so a match shows the cost tracks the TOTAL reduced count, not the layout. Linearity: total ≈ out_tiles × single-output confirms the fast path's per-output loop is linear and each output behaves like the 1-D reduce.

On this board the `reduce_tile` column matches the 1-D ref to within ±7 ns (row/col to ±1 ns), but the 2-D `acc_via_add` (the inline per-output kernel) is ~10–15% faster than the 1-D example's `fast` kernel (row R=32: 641 vs 723 ns), so its ratio sits above the 1-D ratio at every R (row 2.12× vs 1.88× at R = 32). Linearity holds with a smaller per-output cost in the multi-output block than in a lone output (row 329 vs 429 ns): the per-kernel fixed cost is paid once per block.
