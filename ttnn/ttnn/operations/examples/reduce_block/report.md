# Reduce over a 2-D (Ht, Wt, NC) block — fast (per-output accumulate+SFPU) vs the reduce library (single core)

box=bh-50-special-adamjanovic-for-reservation-188663  arch=BH  grid=11x10=110 Tensix cores  1350 MHz  cores=1  placement=single-core sharded-L1  N=5 (median)  kernel-iters=200
problem: reduce a 2-D tile block along ONE dim -> MANY output tiles. Input bf16, output fp32, HiFi4.
perf = median ns per whole-block reduce (fp32 accum). accuracy = bf16 accum, max_abs | max ULP_bf16.

| dim | Ht×Wt×NC | out | reduce_tile ns | acc_via_add ns (×) | inline ns (×) | reduce_tile acc | acc_via_add acc |
|---|---|---:|---:|---:|---:|---|---|
| row | 4×2×1 | 4 | 527 | 1148 (0.46×) | 1131 (0.47×) | 4.0e-03 \| 2.1u | 3.4e-03 \| 0.9u |
| row | 4×4×1 | 4 | 817 | 1209 (0.68×) | 1196 (0.68×) | 5.0e-03 \| 2.2u | 3.3e-03 \| 0.9u |
| row | 2×8×1 | 2 | 796 | 747 (1.07×) | 728 (1.09×) | 5.8e-03 \| 1.6u | 3.3e-03 \| 0.8u |
| col | 2×4×1 | 4 | 807 | 994 (0.81×) | 976 (0.83×) | 7.4e-03 \| 2.0u | 3.3e-03 \| 1.1u |
| col | 4×4×1 | 4 | 1298 | 1052 (1.23×) | 1036 (1.25×) | 8.1e-03 \| 3.4u | 3.6e-03 \| 0.9u |
| col | 8×2×1 | 2 | 1210 | 669 (1.81×) | 651 (1.86×) | 5.8e-03 \| 2.7u | 3.5e-03 \| 0.9u |
| scalar | 2×2×1 | 1 | 573 | 480 (1.19×) | 463 (1.24×) | 2.6e-03 \| 0.7u | 1.3e-03 \| 0.3u |
| scalar | 4×4×1 | 1 | 1729 | 591 (2.92×) | 574 (3.01×) | 8.1e-04 \| 0.2u | 8.1e-04 \| 0.2u |
| scalar | 2×8×1 | 1 | 1729 | 591 (2.92×) | 574 (3.01×) | 8.1e-04 \| 0.2u | 8.1e-04 \| 0.2u |

Variants: reduce_tile = library default (ReduceAlgorithm::Auto -> ReduceTile, FPU matmul-with-ones); acc_via_add = library with the opt-in ReduceAlgorithm::AccumulateViaAdd; inline = the same algorithm as a hand-written standalone kernel with the one-time init hoisted OUT of the kernel_iters loop. The library no longer runs the heavy binary_op_init_common per call (that is a once-per-kernel boot init); per reduce() call acc_via_add does only a light format reconfig + SFPU-macro load, so it now matches inline to within a small fixed per-call cost. Accuracy of acc_via_add matches inline (same algorithm). AccumulateViaAdd uses one DST register per output tile, so it reduces an arbitrary block without the REDUCE_COL DST/chunk limit the library default chunks around.

## Regime measurements (Wormhole B0 n150)
Source: `test_reduce_block_regimes`, single Tensix core, bf16 in, fp32 accumulation, HiFi4, 200 kernel iters, 11 interleaved trials per variant; median ns per whole-block reduce (min-max in parentheses). The table at the top of this file was measured on Blackhole p150b 11x10.

| dim | block (Ht,Wt,NC) | reduced tiles | out tiles | reduce_tile | accumulate_via_add | inline | speedup (via_add / inline) |
|---|---|---:|---:|---:|---:|---:|---|
| row | (2,32,1) | 32 | 2 | 6977 (6971-6982) | 3343 (3334-3354) | 3306 | 2.09x / 2.11x |
| col | (32,2,1) | 32 | 2 | 5766 (5763-5770) | 3070 (3059-3087) | 3040 | 1.88x / 1.90x |
| scalar | (4,8,1) | 32 | 1 | 5868 (5868-5869) | 1930 (1930-1935) | 1878 | 3.04x / 3.12x |
| row | (4,2,1) | 2 | 4 | 1307 (1294-1328) | 2569 (2559-2586) | 2538 | 0.51x / 0.52x |
| row | (2,4,1) | 4 | 2 | 1240 (1234-1247) | 1523 (1508-1535) | 1483 | 0.81x / 0.84x |
| col | (4,2,1) | 4 | 2 | 1111 (1109-1133) | 1233 (1225-1249) | 1201 | 0.90x / 0.93x |
| scalar | (2,2,1) | 4 | 1 | 1021 (1018-1039) | 1003 (993-1008) | 959 | 1.02x / 1.06x |
| row | (2,8,1) | 8 | 2 | 2060 | 1775 | 1741 | 1.16x / 1.18x (probe) |
| col | (8,2,1) | 8 | 2 | 1792 | 1499 | 1456 | 1.20x / 1.23x (probe) |
| row | (2,16,1) | 16 | 2 | 3694 | 2303 | 2259 | 1.60x / 1.64x (probe) |

Three runs of the regime test gave speedups identical to +-0.01x (row32 2.09x x3, col32 1.88x x3, scalar32 3.03-3.04x, row2 0.51x x3, row4 0.81x x3, col4 0.90x x3, scalar4 1.02x x3). The three `(probe)` rows are from a single exploratory run, not asserted.

## Blackhole p150b 11x10 — bh-50-special-adamjanovic-for-reservation-188663

| stamp | value |
|---|---|
| arch / board | Blackhole p150b, compute grid 11×10 = 110 Tensix cores (card 5, fw 19.7.0), AICLK 1350 MHz (this test uses 1 Tensix core) |
| build | Release, with the arch-agnostic regimes tests |
| metric / method | `test_reduce_block_device_perf` (the table at the top of this file: N=5 median, kernel-iters 200, bf16 in, fp32 out, HiFi4; perf at fp32 accum, accuracy at bf16 accum), `test_reduce_block_regimes` (11 interleaved trials, median (min-max over the trials of 3 passes)), and one 11-trial interleaved probe run for the `(probe)` rows |

### Regimes (`test_reduce_block_regimes` on BH p150b 11x10, plus sweep and probe cells)

| dim | block (Ht,Wt,NC) | reduced tiles | out tiles | reduce_tile | accumulate_via_add | inline | speedup (via_add / inline) | verdict |
|---|---|---:|---:|---:|---:|---:|---|---|
| row | (2,32,1) | 32 | 2 | 2541 (2541-2541) | 1167 (1167-1303) | 1148 | 2.18x / 2.21x | helps |
| col | (32,2,1) | 32 | 2 | 4159 (4158-4161) | 1087 (1087-1087) | 1070 | 3.83x / 3.89x | helps |
| scalar | (4,8,1) | 32 | 1 | 3270 (3269-3272) | 734 (732-736) | 715 | 4.46x / 4.57x | helps |
| row | (2,16,1) | 16 | 2 | 1378 (1378-1380) | 879 (879-925) | 860 | 1.57x / 1.60x | probe — not asserted — WH 1.60x (probe) |
| col | (8,2,1) | 8 | 2 | 1210 | 669 | 651 | 1.81x / 1.86x | sweep — not asserted — WH 1.20x (probe) |
| row | (2,8,1) | 8 | 2 | 796 | 747 | 728 | 1.07x / 1.09x | sweep — not asserted — marginal gain; WH 1.16x (probe) |
| col | (4,2,1) | 4 | 2 | 715 (715-716) | 601 (601-606) | 584 | 1.19x / 1.22x | measure (logged only — verdict differs by arch) — WH 0.90x |
| scalar | (2,2,1) | 4 | 1 | 573 (573-576) | 480 (479-483) | 463 | 1.19x / 1.24x | measure (logged only — edge on WH 1.02-1.18x) |
| row | (2,4,1) | 4 | 2 | 505 (505-506) | 680 (680-681) | 665 | 0.74x / 0.76x | does_not_help |
| row | (4,2,1) | 2 | 4 | 527 (527-527) | 1148 (1148-1149) | 1131 | 0.46x / 0.47x | does_not_help |
| col | (2,2,1) | 2 | 2 | 468 (468-468) | 567 (566-567) | 549 | 0.83x / 0.85x | probe — not asserted |
| scalar | (2,1,1) | 2 | 1 | 374 (374-374) | 461 (461-461) | 445 | 0.81x / 0.84x | probe — not asserted |

(col (8,2,1) and row (2,8,1) ns are the device_perf sweep medians at the top of this file.) Every regime's speedup was
identical to ±0.001x across the 3 passes.

### Reading it
- Crossovers move per dim: col and scalar pay from 4 reduced tiles on BH p150b (1.19x / 1.19x), row loses at 4
  (0.74x), gains marginally at 8 (1.07x) and clearly at 16 (1.57x) and 32 (2.18x); WH B0 n150 is row 8, col 8,
  scalar ~4–8.
- The dim ordering at 32 reduced tiles is reversed from WH B0 n150: col 3.83x > row 2.18x here, because the
  library's REDUCE_COL is the dearer datapath on BH p150b (~65 ns vs ~40 ns per input tile from `reduce_tile` at
  32 reduced tiles).
- At 32 reduced tiles `reduce_tile` is ~2.7x (row) / ~1.4x (col) / ~1.8x (scalar) faster than on WH B0 n150, while
  `accumulate_via_add` is ~2.6–2.9x faster for every dim — so the accumulate path wins more on col and scalar and
  about the same on row.
- `inline` is ~2–3 % faster than `accumulate_via_add` everywhere (the per-`reduce()`-call reconfig it hoists).
- The code's `dispatch` thresholds (row=4, col=8, scalar=8, one table for every arch) do not fit this board: row at
  4 reduced tiles loses (0.74x), col and scalar already pay at 4. A per-arch table would be row 8, col 4, scalar 4.
- Accuracy (bf16 accumulation, table at the top): `acc_via_add` ≤ ~3.6e-3 max_abs and ≤ 1.1 ULP, below `reduce_tile`
  in every cell except the two wide scalar blocks, where both are 8.1e-4.
