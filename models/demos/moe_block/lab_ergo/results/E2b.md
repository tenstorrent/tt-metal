# E2b: tt-blaze's RMS norm in our two placements, one core, H 8192, chip 2

Date 2026-12-01. Blackhole p300c, one core (0,0), **slow dispatch + `--profile`** (as E2; see "Trap" below for why not
fast). Every number is the slope of the median DEVICE KERNEL DURATION (5 timed calls after 1 warm-up, spread < 0.5%)
between two row counts (combine: R 256 / 1024 rows; down: 64 / 256 blocks; partials: 64 / 256 batches), so launch
and setup drop out. Cycles at 1.35 GHz. Math fidelity HiFi4 unless marked (E2 was HiFi4).
tt-blaze clone `/localdev/mstaletovic/tt-blaze` at e3ded59 (read only). Budgets: the **4x4 target at T 10240**
(coordinator): **8.5 us a landed row per accumulator** (5120 rows a chip / 19 cells ~ 270 rows in ~2.3 ms);
down side: 16 experts x 320 rows = 160 blocks of 32 tokens a down core in ~2.3 ms = **14.4 us a 32 x 256 block**.

## 1. How tt-blaze does RMS norm

Paths are under `/localdev/mstaletovic/tt-blaze/blaze/`.

**The LLK `batched_row_norm`** ("temporary public LLK pending upstream"):
API `kernels/kernel_includes/tt_metal/hw/inc/api/compute/experimental/batched_row_norm.h`, llk_api wrapper
`.../hw/ckernels/blackhole/metal/llk_api/experimental/llk_sfpu/llk_math_eltwise_unary_sfpu_batched_row_norm.h`,
SFPU body `.../tt-llk/tt_llk_blackhole/common/inc/sfpu/experimental/ckernel_sfpu_batched_row_norm.h` (+ `_common.h`).
- Rows: M in {1, 2, 4, 8} independent rows a tile, native (M,32) tiles or zero-copy "stacked" (16,32)/(32,32) views
  that hold TILE_H/M consecutive (M,32) tiles (sfpu header :1-25, `valid_tile_h` :57). **A (32,32) tile with 32
  independent rows is not supported**; a (32,32) tile as *one* row of 1024 values is (M 1, TILE_H 32). Up to 8 tiles a
  call (`kMaxUnrollTiles` :49), checked against DEST capacity of the sync mode: half sync = 4 fp32 / 8 bf16 tiles, full
  sync = 8 / 16 (llk wrapper :30-35).
- `_calculate_batched_row_rmsnorm_` (:627-645): **single pass in DEST** - `sum_squares` (:450, two fp32 LREG
  accumulators for even/odd column vectors over all tiles/faces/row groups), `reduce_row_lanes` (:247: `subvec_sum` lane
  fold + `subvec_transp` folds the 4 sub-vectors that belong to one row when M = 1), `scale_add_rsqrt` (:572:
  `x * 1/width + eps`, then `_calculate_sqrt_body_<APPROX, reciprocal=true, FAST_APPROX>` from metal's
  ckernel_sfpu_sqrt.h: a magic-constant seed plus polynomial + one Newton step, "SQRT_23-bits"; `fast_approx` takes the
  10-bit variant), `scale_tiles` (:516, 4-wide `scale4` stores to keep the SFPU pipeline busy). All statistics live in
  fp32 LREGs; only the final store rounds for a bf16 DEST (`round_for_dest`, RNE). `_halves_` (:656) gives M = 8 rows the
  M = 1 summation order (bit-identical to single rows).
- FPU-assisted tail `_calculate_batched_row_reduce_scale_add_rsqrt_` (:690): sums pre-squared tiles (FPU ELWMUL
  products) per row, rsqrt, and writes 1/RMS as a column vector (`store_row_vector` :324) into tile 0: face 0 only for
  `bcast_col_dest_reuse`, all faces for an L1 pack and `mul_tiles_bcast_cols`.
- K-chunk statistics (wide rows / rows split over cores): `_sum_to_stat_` (:868, raw per-row sum of squares into face 1
  of a stats tile), `_sum_stats_` (:891, add several cores' stat pages in fp32), `_stat_to_rsqrt_row_` (:925). The
  **hi+lo double-bf16** encoding (`store_packed_stat` :300): with a bf16 stats CB each statistic is stored as
  hi = bf16(x), lo = bf16(x - hi) in the even/odd column vectors, ~15-16 mantissa bits through a bf16 L1 page.
- Accuracy claim: the LLK test (`kernels/tests/python_tests/test_batched_row_norm_llk.py:141`) holds rtol/atol 1e-4 with
  fp32 DEST, 2e-2 with bf16 DEST.

**The RMSNorm micro op** (`ops/micro/rmsnorm/kernels/op.hpp`): for 16/32-row compute tiles (our case) it does **not** use
the SFPU single pass. It squares on the FPU into 1 DEST tile (`accumulate_squares_partial`, `kernels/accumulate_squares_partial.hpp`,
:413-417), `batched_row_reduce_scale_add_rsqrt` face0_only (:418), then FPU `bcast_col_dest_reuse` (srcB <- DEST face-0
column, `clear_dest`; :427-433; LLK `kernels/kernel_includes/.../experimental/bcast_col_dest_reuse.h`), then gamma by
`mul_reuse_dest` (:449-466). `batched_row_rmsnorm` is used only for native short (M,32) tiles (:434-447). Rows wider
than DEST ("wide", :501-620): 1/RMS packed to a 1-page `rsqrt_cb`, then chunks of `mul_tiles_bcast_cols`.
Modes `reduce` / `apply` (:369-390, :221-258) serve RMSNormChunked.

**Multi-core patterns**
- `ops/fused/row_rms/op.py` (RowRms, the deferred norm of an (M,K) block, K over cores): EltwiseMul squares (bf16
  DEST, packed bf16) (:55), Matmul against a bf4 ones [K x 32] tensor (:90) -> an (M,32) tile whose row m is the
  partial sum in every column, Gather the per-core tiles (:92), `RsqrtScalar` (:103,
  `ops/micro/rmsnorm_dist_rsqrt_scalar/kernels/op.hpp`): copy + `add_reuse_dest` sums the gathered tiles elementwise,
  `add_rsqrt_tile` over the whole tile -> row m = 1/RMS(x[m]). Applied later by `ScaleApply(per_row=True)`
  (`ops/micro/rmsnorm_dist_scale_apply/op.py:90-102`).
- `ops/fused/rmsnorm_chunked/op.py` (8 packed rows, K split over C cores): Scatter (:271), RMSNorm `mode="reduce"`
  (:289: per-core per-row sum of squares as one (8,32) hi+lo page), GroupExchange all-gather of the pages (:300), RMSNorm
  `mode="apply"` (:311: add the C pages in fp32, rsqrt with the whole row's width, scale the slice, gamma), Gather (:321).
- `ops/fused/deferred_rmsnorm_matmul/op.py` (FlashNorm): gamma folded offline into the next weight (W' = gamma W),
  `SumOfSquares(+rsqrt)` on the sender (:97, which is `mul_reduce_scalar` + `add_rsqrt` = E2's pass 1), the matmul runs
  on the raw activation (:108-109), the scalar is multicast and applied after (:112-113, ScaleApply with gamma None).
- `distributed_rmsnorm` / `split_rmsnorm` / `tp_rmsnorm`: row-per-core with scatter/gather; a row split over cores
  (gather sum, broadcast scalar back); the same across devices (SumOfSquares -> AllReduce/ReduceToOne -> RsqrtScalar ->
  ScaleApply). `sum_of_squares` (`ops/micro/sum_of_squares/kernels/op.hpp`) is `mul_reduce_scalar_tile_fidelity` - E2
  already measured that primitive.

What is new versus E2: the fp32-exact SFPU statistics (single pass, or FPU squares + SFPU reduce), the DEST-column
broadcast (`bcast_col_dest_reuse`) that avoids the scalar's pack/unpack round trip, the hi+lo stat pages, and the
FlashNorm-style deferral. Everything else (SumOfSquares, ScaleApply) is the E2 primitive set.

## 2. Measurements

New files (no tt-metal or tt-blaze edits; blaze headers included in place via `compiler_include_paths`):
`kernels/e2b_combine_compute.cpp`, `kernels/e2b_down_compute.cpp`, `kernels/e2b_partials_compute.cpp`,
`test_e2b_combine.py`, `test_e2b_down.py`; run logs `results/e2b_runlog_{combine,combine_hifi2,down}.jsonl`.

How to run (parse with `e2_parse.py <csv> <runlog>`):
```
rm -f models/demos/moe_block/lab_ergo/results/e2b_runlog.jsonl
E2_RS=256,1024 E2_TIMED=5 scripts/run_safe_pytest_fanout.sh --chip 2 --slow --profile --run-all models/demos/moe_block/lab_ergo/test_e2b_combine.py
E2_RS=64,256  E2_TIMED=5 scripts/run_safe_pytest_fanout.sh --chip 2 --slow --profile --run-all models/demos/moe_block/lab_ergo/test_e2b_down.py
```
Env: `E2B_FID=hifi2|lofi` (+ `E2B_TAG`), `E2B_TF32B=0` (turn off the srcA/srcB fp32 reconfig below), `E2B_BLAZE_ROOT`.
Each combine test first runs R = 8 (one row a token) and prints the per-row scale error
(sum(out x ref)/sum(ref^2) - 1) and max abs error / max |ref| against torch float64.

### 2a. Combine side (a landed bf16 row = 8 flat 32x32 tiles; the route weight w and the fp32 accumulate included)

Variants (`e2b_combine_compute.cpp`):
- **A** today: row x w (FPU bcast scalar), packed onto the token's fp32 sum (E2's A).
- **S** blaze SFPU single pass: copy 8 tiles -> one SFPU call (blaze's `sum_squares` / `scale_add_rsqrt` /
  `scale_tiles` <M 1, TILE_H 32, 8 tiles>, with w folded into the row's 1/RMS) -> pack. Needs 8 tiles in a section:
  bf16 DEST half sync or fp32 DEST full sync.
- **F** blaze RMSNorm op's 32x32 path: FPU squares into DST[0] -> `batched_row_reduce_scale_add_rsqrt` (face 0) -> x w
  (lab SFPU on face 0) -> `bcast_col_dest_reuse` 8 tiles. Same DEST needs as S.
- **Fw** F's wide path for fp32 half sync: 1/RMS x w packed to a 1-page CB, then 2 x 4 `mul_tiles_bcast_cols`.
  (This is what the K-chunk / 2 x 4 option comes down to for one core: the sum needs only one DEST tile, so no
  `sum_to_stat` chunks are needed; the 2 x 4 split is only in the apply.)
- **T** apply only: the row's scale is given (computed batched, 2b), read from an L1 tile, filled into DST[0] face 0
  (SFPU), `bcast_col_dest_reuse` in chunks of the DEST capacity. This is the combine's cost when the down cores send the
  partial sums.
- `_g`: then DEST *= g[e] (`mul_reuse_dest`, g from an L1 table).

ns a row (% of the 8.5 us 4x4 budget); scale error = mean (min..max) per row, with the fp32 srcA/srcB reconfig (TF32B):

| variant | HiFi4 ns | % | over A | HiFi2 ns | scale error (HiFi4) | max abs err / max ref |
|---|---|---|---|---|---|---|
| A_fp32 (today) | 524 | 6.2 | - | 301 | exact | 0 |
| A_bf16 | 515 | 6.1 | - | 286 | +1.6e-3 (bf16 DEST rounding) | 5.5e-3 |
| E2 B_bf16_fpu (mul_reduce_scalar 2 pass, E2) | 1458 | 17.2 | +948 | | +2.5e-3 (+1.5e-3 with E2's srcA fix) | 1.7e-3 |
| **S_bf16** (SFPU single pass) | 1416 | 16.7 | +901 | | **+1.5e-5** (-9e-5..+1.3e-4) | 2.2e-3 |
| **S_fp32full** | 1424 | 16.8 | +900 | | **+6e-8** | 1.0e-7 |
| **F_bf16** (FPU sq + SFPU reduce + bcast_col) | 1193 | 14.0 | +678 | **622** (+336) | +8.7e-4 (-2.7e-3..+3.6e-3) | 5.9e-3 |
| F_fp32full | 1410 | 16.6 | +886 | 844 | -3.6e-4 (TF32B 0: -2.7e-3) | 5.8e-4 |
| Fw_fp32 (2 x 4, rsqrt CB) | 1478 | 17.4 | +954 | | -3.6e-4 | 5.8e-4 |
| **T_fp32** (scale given) | 605 | 7.1 | **+81** | 320 | -3.6e-4 | 5.8e-4 |
| **T_bf16** | 546 | 6.4 | **+31** | 274 | +5e-4 | 6.5e-3 |
| T_fp32full | 790 | 9.3 | +266 | | -3.6e-4 | 5.8e-4 |
| A_fp32_g | 1379 | 16.2 | +855 (g) | 810 | -6.8e-4 | 1.0e-3 |
| S_bf16_g | 2274 | 26.8 | +1759 | 1991 | +8.3e-4 | 5.3e-3 |
| S_fp32full_g | 2290 | 26.9 | +1766 | | -6.9e-4 | 1.2e-3 |
| F_bf16_g | 2029 | 23.9 | +1514 | 1172 | +1.7e-3 | 9.0e-3 |
| F_fp32full_g | 2234 | 26.3 | +1710 | | -1.1e-3 | 1.7e-3 |
| Fw_fp32_g | 2326 | 27.4 | +1802 | | -1.1e-3 | 1.7e-3 |
| T_fp32_g | 1448 | 17.0 | +924 | 880 | -1.1e-3 | 1.7e-3 |
| T_bf16_g | 1382 | 16.3 | +867 | 814 | +1.3e-3 | 7.6e-3 |

HiFi2 accuracy: every FPU product gets a ~-0.3..-0.4% scale bias (A_fp32 -4.4e-3, F_bf16 -1.8e-3, T_fp32 -5.5e-3,
A_fp32_g -8.1e-3); LoFi -1..-5% (not usable). The S path's statistics are SFPU fp32 and do not depend on fidelity.

What it says:
- **batched_row_norm does not make the combine-side norm cheap.** The SFPU single pass costs +0.90 us a row (10.6% of
  the 8.5 us budget), the same as E2's two-pass B (+0.95). The SFPU is the bottleneck: 256 vectors read twice and
  written once (~1300 SFPU cycles a row). Its win is accuracy: exact (1e-7 in fp32 DEST, 1.5e-5 in bf16 DEST), where
  E2's `mul_reduce_scalar` was 0.3-0.5% low and deepseek's RMSNormSingleCore 0.2-2.3% low.
- blaze's op path (F: FPU squares, SFPU reduce one tile, FPU column-broadcast from DEST) is the fastest norm: +0.68 us
  at HiFi4 (8%), **+0.34 us at HiFi2 (4%)** in bf16 DEST. The cost is the FPU passes at the program's fidelity, not the
  scalar chain E2 found (the 1/RMS never leaves DEST). It needs 8 tiles in a DEST section (bf16 DEST, or fp32 + full sync,
  which costs the pack overlap: F_fp32full = Fw = ~1.4-1.5 us).
- **Applying a given scale is nearly free: T = A + 31..81 ns** (bf16 / fp32 DEST, half sync). The DEST-column broadcast
  is as cheap as today's bcast-scalar from the weight CB. This is the combine's whole norm cost when the sum comes from the
  down cores and the rsqrt is batched (2b: +14..21 ns a row). E2's B1 (+1121 ns, scalar packed and unpacked per row) is
  replaced by +50..100 ns.
- **g on the combine costs as much as the norm or more**: +855 ns a row at HiFi4 (8 `mul_reuse_dest` tiles, ~105 ns
  each), +510 at HiFi2. With g, every combine-side variant is 14-27% of the budget (HiFi2 F_bf16_g: 13.8%).
- The fp32 DEST -> srcA/srcB moves truncate to the row CB's bf16 unless srcA/srcB are reconfigured to an fp32 CB: F/T
  -2.7e-3 -> -3.6e-4, g -2.7e-3 -> -6.8e-4 (KNOWLEDGE).

### 2b. Down side (32 tokens x 256 columns = 8 tiles) and the combine's batched partial-to-scale

Per block, ns (% of the 14.4 us 4x4 block budget), `e2b_down_compute.cpp`:

| variant | ns/block | over D0 | % | partial sum error (vs fp64) |
|---|---|---|---|---|
| D0 y -> out copy | 311 | - | - | - |
| **D3 E2: + diag(Y Y^T)** (8 tile matmuls) | 638 | **+327** | 2.3 | 1.7e-4 max, +5.5e-5 mean |
| D1 E2: y x g + diag | 951 | +640 | 4.4 | same |
| D4 blaze RowRms: + squares (packed bf16) + matmul against ones | 1325 | +1014 | 7.0 | 9.0e-4 max, +3.5e-4 mean |
| D5 RowRms with y x g | 1650 | +1339 | 9.3 | same |

(E2 reference, same harness: D1 951, D3 638 - reproduced exactly. E2's y_quant SFPU sum (YQ2) remains the quantized-y
option: +1.74 us a block inside the y_quant pass, fp32 exact.) **blaze's RowRms way is 3x E2's diag on our block**: it
squares in a separate FPU pass and packs/unpacks the 8 squares tiles before the same 8 matmuls; and it rounds the squares
to bf16 (+3.5e-4 bias). batched_row_norm itself can't run here (32 independent rows a tile).

Combine's partial-to-scale, per batch of 32 routes (one fp32 tile: row r = route r's 32 down-core partials, the
trailers stacked; w tile row r = w_r), `e2b_partials_compute.cpp`:

| variant | ns / 32 routes | ns a route | scale error |
|---|---|---|---|
| P0 SFPU row sum (blaze `subvec_sum`) + rsqrt (`_calculate_sqrt_body_`) x w | 575 | 18 | -1.7e-4 mean, 6.6e-4 max (tf32 copy) |
| **P0 with UnpackToDestFp32** | 683 | **21** | **5e-9 mean, 1.5e-7 max** |
| P1 RowRms/RsqrtScalar style: matmul(partials, fp32 ones) + same SFPU | 449 | 14 | -1.7e-4, 6.6e-4 (tf32) |

So the combine's whole scalar path with down-core sums = T + P/32 = **+50 ns (bf16 DEST) .. +100 ns (fp32 DEST) a row
over today, ~1% of the 8.5 us budget**, against E2's B1 +1121 ns. (Not measured: stacking the 32 trailers into a tile:
two 64 B face-row copies a row on a data-movement core.)

### 2c. Accuracy summary (scale error vs torch fp64)
- blaze SFPU stats are exact: S_fp32full 6e-8, S_bf16 1.5e-5, P0_u2d 5e-9. Compare E2's `mul_reduce_scalar` -0.5%
  (-0.3% fixed), deepseek_v3_b1 RMSNormSingleCore -0.2..-2.3%.
- The remaining errors are elsewhere: tf32 truncation of the scale when it moves DEST -> srcB (-3.6e-4), bf16 rounding of
  the scaled row in a bf16 DEST (max abs 2-6e-3 / max ref, unbiased), g via srcA (-7e-4), HiFi2 products (-0.3..-0.4%).
- Down partials: diag(Y Y^T) 1.7e-4 (bf16 y, HiFi4), RowRms 9e-4 (bf16 squares), y_quant SFPU (E2) 1e-7.

## 3. Recommendation update (4x4 at T 10240)

**E2's conclusion stands, and tt-blaze's pieces make the combine half of it cheaper: sums of squares on the down cores
(and g there), the combine turns 32 partials into w x rsqrt for 32 routes at once and applies it by a DEST-column
broadcast.**

1. Combine-side norm with batched_row_norm: +0.90 us a row (10.6% of 8.5 us) - not cheaper than E2's B. blaze's FPU
   path: +0.68 us (8%) at HiFi4, +0.34 us (4%) at HiFi2 with bf16 DEST - just inside G2's 5% on its own, but:
   - **g[e]**: +0.86 us (HiFi4) / +0.51 (HiFi2) a row on the combine, so with g the combine-side norm is 14-27% of the
     budget (HiFi2 F_bf16_g 13.8%), plus g's delivery: 16 KB a row from DRAM = 84 MB a layer on a 4x4 chip at T 10240
     (5120 rows), ~160 us of DRAM against the experts' 1507 us DRAM bound (+11%), or a 4 MB g table that does not fit the
     19 combine cells (E3). On the down core g is free in L1 and costs +0.31 us a block (2.2%, D1 - D3) at HiFi4.
   - **The payload**: on the 4x4 the wire rows are fp8 (playbook). The combine would have to dequantize (per-16 pow2
     scales) before squaring - the F path's FPU squares can't read the raw bytes, so it is the RowWeigher's SFPU dequant
     into fp32 DEST, then the SFPU single pass (S, +0.9 us; and an 8-tile fp32 row needs full sync), and it squares the
     *quantized* y. With H-halves, each half lacks the other half's sum (a pairwise exchange a route).
   - L1: ~1k fewer tokens on the 4x4 (E3), and no pre-summing on the source.
   So the combine-side placement is not attractive even with blaze's LLK: the norm itself would fit (HiFi2, bf16 DEST,
   bf16 rows), but g and fp8 rows don't.
2. Down side as recommended by E2, with two refinements from E2b:
   - keep E2's **diag(Y Y^T)** matmul for bf16 y (+0.33 us a block, 2.3% of 14.4 us; with g +0.64, 4.4%), or the y_quant
     SFPU sum for quantized y (E2 YQ2); not blaze's RowRms (+1.0 us, 7%, less accurate).
   - **combine: batch the rsqrt** over 32 routes (P0 with UnpackToDestFp32, 21 ns a route, exact; or P1 14 ns) and
     apply the per-route scale with `bcast_col_dest_reuse` from a DEST column filled by the SFPU (T: +31..81 ns over A).
     Total ~+50..100 ns a row (~1%), against +1.1 us in E2's B1. The weight w folds into the same scale for free.
3. Two side notes for the real accumulator: check its math fidelity (HiFi4 -> HiFi2 halves the accumulate, 515 -> 286 ns,
   at a ~-0.4% scale bias); and any fp32 DEST -> src move (g multiply, column broadcast) needs srcA/srcB reconfigured
   to an fp32 CB or it truncates to bf16 (-0.27%).

## Trap / dead ends
- **Fast dispatch hangs every `_g` variant** of `test_e2b_combine.py` (L1-backed 64-page g table pushed once by the feed);
  `--slow` passes, and E2's C (same pattern) passes fast. Not root-caused; all E2b timing is slow dispatch (one core,
  FIRST TO LAST START ~0.1 us, as E2). Four hangs = four chip-2 resets during bring-up.
- A g multiply after a chunk that reconfigured srcA/srcB to fp32 corrupts the next chunk's row unpack (Fw_g, T_g gave
  garbage / -50%) until srcA/srcB are reconfigured per chunk.
- fp32 partials x bf16 ones in a matmul gave NaN (P1); fp32 ones work.
- HiFi2/LoFi bias (above): HiFi2 is a speed lever only if a ~0.4% scale bias is acceptable; LoFi is not.
- The K-chunk stats functions (`sum_to_stat`/`sum_stats`/`stat_to_rsqrt_row`) were not needed on one core: the sum of a
  row needs one DEST tile (FPU squares accumulate), so the fp32-half-sync option is Fw (1/RMS through a 1-page CB),
  measured at 1.48 us. Their place is cross-core (RMSNormChunked) - for us that is the H-halves split, which the
  down-core sums already serve.

## Not done
- fp8 / int8 rows on the combine side with batched_row_norm (dequant + S); the real accumulator's landing/meta loop.
- Fast-dispatch root cause of the `_g` hang.
- Stacking trailers into the partials tile on the data-movement side; P on a real combine core.
- The y_quant pass with a 32-row diag on the real down core (E2's open item).
