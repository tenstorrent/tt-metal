# AccumulateViaAdd vs ReduceTile — perf across math fidelity x reduce dim x tiles/output (single core)

box=bh-50-special-adamjanovic-for-reservation-188663  arch=BH  grid=11x10=110 Tensix cores (1 used)  1350 MHz  N=3 (median)  kernel-iters=100  input bf16, output fp32, fp32 accum. R = reduced tiles per (single) output tile; row=(1,R,1), col=(R,1,1), scalar=(1,2,1)/(2,4,1)/(4,8,1).
ns = median device-kernel ns per whole-block reduce. (×) = reduce_tile_ns / acc_via_add_ns (>1 = fast path wins).
acc = max_abs error vs fp64 (fp32 accum).

## LoFi

| dim | R | reduce_tile ns | acc_via_add ns | × | rt acc | ava acc |
|---|---:|---:|---:|---:|---|---|
| row | 2 | 233 | 391 | 0.60× | 1.8e-03 | 2.8e-04 |
| row | 8 | 383 | 449 | 0.85× | 1.5e-03 | 1.4e-04 |
| row | 32 | 965 | 661 | 1.46× | 1.4e-03 | 5.9e-05 |
| col | 2 | 202 | 350 | 0.58× | 1.1e-02 | 2.4e-04 |
| col | 8 | 311 | 408 | 0.76× | 9.9e-03 | 1.4e-04 |
| col | 32 | 720 | 621 | 1.16× | 9.5e-03 | 6.4e-05 |
| scalar | 2 | 256 | 462 | 0.55× | 2.4e-02 | 1.5e-05 |
| scalar | 8 | 491 | 521 | 0.94× | 2.6e-02 | 7.1e-06 |
| scalar | 32 | 1399 | 735 | 1.90× | 2.6e-02 | 8.3e-06 |

## HiFi2

| dim | R | reduce_tile ns | acc_via_add ns | × | rt acc | ava acc |
|---|---:|---:|---:|---:|---|---|
| row | 2 | 246 | 391 | 0.63× | 1.8e-03 | 2.8e-04 |
| row | 8 | 394 | 448 | 0.88× | 1.5e-03 | 1.4e-04 |
| row | 32 | 979 | 664 | 1.47× | 1.4e-03 | 5.9e-05 |
| col | 2 | 227 | 351 | 0.65× | 2.3e-04 | 2.4e-04 |
| col | 8 | 385 | 408 | 0.94× | 1.4e-04 | 1.4e-04 |
| col | 32 | 1004 | 621 | 1.62× | 6.1e-05 | 6.4e-05 |
| scalar | 2 | 288 | 462 | 0.62× | 6.1e-03 | 1.5e-05 |
| scalar | 8 | 606 | 521 | 1.16× | 5.9e-03 | 7.1e-06 |
| scalar | 32 | 1850 | 735 | 2.52× | 5.9e-03 | 8.3e-06 |

## HiFi3

| dim | R | reduce_tile ns | acc_via_add ns | × | rt acc | ava acc |
|---|---:|---:|---:|---:|---|---|
| row | 2 | 255 | 391 | 0.65× | 2.8e-04 | 2.8e-04 |
| row | 8 | 420 | 448 | 0.94× | 1.3e-04 | 1.4e-04 |
| row | 32 | 1076 | 662 | 1.63× | 5.9e-05 | 5.9e-05 |
| col | 2 | 261 | 350 | 0.74× | 2.3e-04 | 2.4e-04 |
| col | 8 | 520 | 408 | 1.27× | 1.4e-04 | 1.4e-04 |
| col | 32 | 1569 | 621 | 2.53× | 6.1e-05 | 6.4e-05 |
| scalar | 2 | 328 | 462 | 0.71× | 5.2e-04 | 1.5e-05 |
| scalar | 8 | 783 | 521 | 1.50× | 5.4e-04 | 7.1e-06 |
| scalar | 32 | 2563 | 735 | 3.49× | 5.3e-04 | 8.3e-06 |

## HiFi4

| dim | R | reduce_tile ns | acc_via_add ns | × | rt acc | ava acc |
|---|---:|---:|---:|---:|---|---|
| row | 2 | 272 | 391 | 0.70× | 2.8e-04 | 2.8e-04 |
| row | 8 | 491 | 448 | 1.10× | 1.3e-04 | 1.4e-04 |
| row | 32 | 1362 | 661 | 2.06× | 5.9e-05 | 5.9e-05 |
| col | 2 | 297 | 351 | 0.85× | 2.3e-04 | 2.4e-04 |
| col | 8 | 665 | 408 | 1.63× | 1.4e-04 | 1.4e-04 |
| col | 32 | 2136 | 621 | 3.44× | 6.1e-05 | 6.4e-05 |
| scalar | 2 | 375 | 462 | 0.81× | 4.1e-04 | 1.5e-05 |
| scalar | 8 | 959 | 521 | 1.84× | 4.0e-04 | 7.1e-06 |
| scalar | 32 | 3271 | 735 | 4.45× | 4.2e-04 | 8.3e-06 |

## Speedup pivot (reduce_tile ns / acc_via_add ns)

| dim | R | LoFi | HiFi2 | HiFi3 | HiFi4 |
|---|---:|---:|---:|---:|---:|
| row | 2 | 0.60× | 0.63× | 0.65× | 0.70× |
| row | 8 | 0.85× | 0.88× | 0.94× | 1.10× |
| row | 32 | 1.46× | 1.47× | 1.63× | 2.06× |
| col | 2 | 0.58× | 0.65× | 0.74× | 0.85× |
| col | 8 | 0.76× | 0.94× | 1.27× | 1.63× |
| col | 32 | 1.16× | 1.62× | 2.53× | 3.44× |
| scalar | 2 | 0.55× | 0.62× | 0.71× | 0.81× |
| scalar | 8 | 0.94× | 1.16× | 1.50× | 1.84× |
| scalar | 32 | 1.90× | 2.52× | 3.49× | 4.45× |

Reading: `acc_via_add` is fidelity-flat (pure `add_tiles` + SFPU finalize, ~391/448/661 ns row, 350/408/621 col, 462/521/735 scalar at R = 2/8/32), while `reduce_tile` gets cheaper at lower fidelity. At HiFi4 the fast path wins from R = 8 on every dim; at LoFi only at R = 32 (row 1.46×, col 1.16×, scalar 1.90×). The library's REDUCE_ROW gains least from a lower fidelity (R = 32: 1362 → 965 ns HiFi4 → LoFi, 1.4×; col 2136 → 720 ns, 3.0×; scalar 3271 → 1399 ns, 2.3×), so across fidelities the row win spans only 1.46× – 2.06×, col 1.16× – 3.44×, scalar 1.90× – 4.45×. LoFi/HiFi2 `reduce_tile` lose accuracy on col (LoFi 9.5e-03) and scalar (LoFi 2.6e-02); `acc_via_add` accuracy does not depend on fidelity.
