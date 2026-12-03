# E2c: a combine-side norm on metal's `rmsnorm.h` (DEST-scalar reuse), one core, H 8192, chip 2

Date 2026-12-01. Blackhole p300c, one core (0,0), slow dispatch + `--profile` (E2/E2b harness; FIRST TO LAST START
<= 177 ns). Every number is the slope of the median DEVICE KERNEL DURATION (5 timed calls after 1 warm-up, spread
<= 0.5%) between R 256 and 1024 rows, so launch and setup drop out. Budget: 8.5 us a landed row (4x4, T 10240, E2b).

## What `rmsnorm.h` gives (read from the code)

- `rmsnorm_mul_bcast_scalar_reuse_tiles<N, clear_dest>(cb, tile, src, dst)` (+ `_init`, `_fidelity`): MOVD2B moves row 0
  of DEST tile `src` into srcB, optional ZEROACC of the whole section (after the move, so `src == dst` is fine), then an
  ELWMUL MOP with a srcB scalar broadcast over N tiles unpacked from `cb` (unpack: `llk_unpack_A_rmsnorm_init`, srcB
  gets a dummy dvalid). The scalar never goes through L1. deepseek_v3_b1 (`unified_kernels/rmsnorm.hpp:132-160`) uses it
  with the whole row in one section: `mul_reduce_scalar_tile` -> `add_rsqrt_tile` -> this with `clear_dest`, src = dst = 0.
- `mul_reduce_scalar_chunked_tile<num_tiles, cap>`: the old per-tile-product reduce in batches of cap-1, a DEST slot
  as accumulator (SFPU `fill_tile` + `add_binary_tile` on the full tile each batch). Requires num_tiles > cap.
- #57943 (9a34f7b1f90) added: `add_rsqrt_tile<.., input_scale>` (1/N at fp32 on the SFPU), `accumulate_in_one_tile`
  for `mul_reduce_scalar_tile` (all products into DEST[0]: no capacity limit, faster), and explicit-fidelity variants.

## Variants (`kernels/e2c_combine_compute.cpp`, `test_e2c_combine.py`; feed/parse from E2)

Route weight w (bf16) folded on the SFPU into the scalar (one vector); output packed with L1 accumulation onto the
token's fp32 sum, as today. Default: fp32 srcA for the reduce's product move (TF32A) and fp32 srcB for the scalar
move (TF32B), `input_scale` = 1/H (ISCALE).
- **A** today: row x w (FPU bcast scalar from the w CB).
- **R1** full combine-side norm, one section holds the row (fp32 full sync, or bf16 DEST half sync): sum of squares
  (`c` chunked cap 4 / `o` one-tile) -> add_rsqrt -> x w -> `rmsnorm_mul_bcast_scalar_reuse_tiles<8, clear>`.
- **R1h** fp32 half sync (4 slots): section 1 = sum + 3 output tiles beside the scalar (scalar also packed to a CB),
  sections 2, 3 = scalar copied back from the CB, 3 + 2 tiles.
- **R2s** the row's sum of squares arrives as one fp32 number: per DEST chunk, SFPU fill -> add_rsqrt -> x w -> rmsnorm bcast.
- **R2p** the 32 down-core partials arrive (a trailer row): FPU sum (1-tile mul_reduce x ones) per chunk, then as R2s.
- **R2t** the scale w x rsqrt arrives ready (batched over 32 routes elsewhere: E2b P0, 21 ns a route): fill -> bcast.
- **R2s1** R2s with one tile a rmsnorm call (works on Bfp8_b rows, below).
- `_g` (R3): then DEST *= g[e] (`mul_reuse_dest` DEST_TO_SRCA, g from an L1 table), as E2/E2b.

## Results, ns a row (over A in the same DEST mode)

| variant | HiFi4 | over A | HiFi2 | over A | scale err (HiFi4) mean (min..max) | max abs / max ref |
|---|---|---|---|---|---|---|
| A_fp32 (today) | 524 | - | 300 | - | exact | 0 |
| A_bf16 | 514 | - | 286 | - | +1.6e-3 | 5.5e-3 |
| A_fp32full | 762 | (+238 full sync) | 480 | (+180) | exact | 0 |
| **R1o_fp32full** | **1481** | **+957** (+719 over A_full) | **868** | **+568** | +1.38e-3 (+0.96..+1.74e-3) | 1.2e-3 |
| R1c_fp32full (chunked) | 2776 | +2252 | 1900 | +1600 | +1.29e-3 | 1.2e-3 |
| **R1o_bf16** | **1234** | **+720** | **633** | **+348** | -6.0e-3 (-1.1e-2..-2e-3) | 1.3e-2 |
| R1c_bf16 (chunked) | 2548 | +2034 | 1665 | +1379 | -2.0e-3 | 7.2e-3 |
| R1o_fp32half | 1668 | +1143 | 1080 | +780 | +1.38e-3 | 1.2e-3 |
| R1c_fp32half | 2973 | +2448 | 2098 | +1798 | +1.29e-3 | 1.2e-3 |
| R2s_fp32 (sum given) | 643 | +119 | 360 | +60 | -3.6e-4 | 5.8e-4 |
| R2s_bf16 | 571 | +57 | 288 | +2 | -1.5e-3 | 7.7e-3 |
| R2s_fp32full | 818 | +294 | 534 | +234 | -3.6e-4 | 5.8e-4 |
| R2p_fp32 (32 partials, FPU sum a chunk) | 1119 | +595 | 707 | +407 | +2.4e-4 | 3.9e-4 |
| R2p_bf16 | 800 | +286 | 459 | +173 | -2.3e-3 | 7.2e-3 |
| **R2t_fp32** (scale given) | **559** | **+35** | **296** | **-4** | -3.6e-4 | 5.8e-4 |
| **R2t_bf16** | **530** | **+16** | 297 | +11 | -1.9e-3 | 6.5e-3 |
| R2s1_fp32 (1 tile a call) | 750 | +226 | 467 | +167 | -3.6e-4 | 5.8e-4 |
| A_int8 (Bfp8_b rows, FPU) | 523 | - | 306 | - | exact (vs the quantized row) | 0 |
| R2s1_fp32_int8 | 749 | +226 | 465 | +159 | -3.6e-4 | 5.5e-4 |
| A_fp32_g | 1384 | +860 (g) | 828 | +527 | -6.8e-4 | 1.0e-3 |
| R1o_fp32full_g | 2308 | +826 over R1o | 1409 | +541 | +6.9e-4 | 1.0e-3 |
| R1c_fp32full_g | 3603 | +827 over R1c | 2438 | +538 | +5.9e-4 | 1.0e-3 |
| R1o_bf16_g | 2070 | +836 over R1o_bf16 | 1173 | +539 | -5.1e-3 | 1.2e-2 |
| R2s_fp32_g | 1501 | +858 over R2s | 930 | +570 | -1.1e-3 | 1.7e-3 |

HiFi2 accuracy: every FPU product gets E2b's bias (A_fp32 -4.4e-3, R2t_fp32 -5.5e-3, R1o_fp32full -2.8e-3 with
-9.3e-3..+2.7e-3 per row). Run logs: `results/e2c_runlog_{hifi4,hifi2,r2p_hifi4,r2p_hifi2}.jsonl`.

E2b for comparison (same harness): F_bf16 (blaze FPU squares + SFPU reduce + bcast_col) 1193 / 622, F_fp32full 1410 / 844,
S (SFPU single pass) 1416-1424, T_fp32 605 / 320, T_bf16 546 / 274.

### Accuracy toggles (HiFi4, scale error mean)

| | all fixes | no fp32 input scale (#57943 off) | no TF32A (reduce srcA bf16) | no TF32B (scalar srcB bf16) | neither TF32 |
|---|---|---|---|---|---|
| R1o_fp32full | +1.38e-3 | +1.71e-3 | +2.31e-3 | -1.43e-3 | +1.1e-4 (-3.0e-3..+2.7e-3) |
| R1c_fp32full | +1.29e-3 | +1.29e-3 | +2.22e-3 | -1.43e-3 | -5.3e-4 (-3.0e-3..+2.3e-3) |
| R2s_fp32 / R2t_fp32 | -3.6e-4 | | -3.6e-4 | -2.68e-3 | -2.68e-3 |

- **#57943's fp32 input scale does not fix the truncation E2b saw.** It replaces the 1/sqrt(H) scaler (bf16, applied twice
  in the reduce) with an fp32 1/H in add_rsqrt: -3e-4 of scale error at H 8192 for the one-tile sum, nothing for chunked.
- The -0.27% DEST -> src truncation is fixed the E2b way: `reconfig_data_format_srcb(<fp32 CB>)` before the rmsnorm init
  (-2.7e-3 -> -3.6e-4, the tf32 residue). For the sum, srcA in fp32 format during the reduce halves the bias (+2.3e-3 ->
  +1.3e-3); the rest (sum ~0.27% low) stays in mul_reduce_scalar; exact needs an SFPU reduce (blaze S/F, E2b).
- "Neither TF32" looks accurate on the mean only because the two biases cancel; per row it is +-3e-3.

## What it says

1. **The combine-side norm with rmsnorm.h (no g) costs +0.96 us a row at HiFi4 in fp32 DEST (full sync; +0.72 over A
   in full sync), +0.72 us in bf16 DEST; at HiFi2 +0.57 / +0.35 us (6.7% / 4.1% of the 8.5 us budget).** That is
   E2b's blaze F path again (+0.68 / +0.34 bf16), not better. Removing the scalar's pack -> CB -> unpack round trip
   worked (the scalar costs ~nothing now), but what remains is the sum itself: `mul_reduce_scalar_tile` over 8 tiles at the
   program fidelity (#57943's table: 908 cycles HiFi4, 484 HiFi2 = ~93% of the extra). fp32 half sync (R1h, 3 sections,
   scalar via a CB) is worse than full sync (+1.14 us). The chunked API is the slowest option (+2.25 us).
2. **g still costs +0.83..0.86 us a row (HiFi4), +0.54..0.57 (HiFi2)**, whatever the norm path: R3 unchanged.
3. **Placement unchanged: down cores do the sums of squares (+ g), the combine does the scalar.** rmsnorm.h does not
   remove any of E2b's reasons (g, fp8 wire rows need a dequant before squaring, H-halves need the full row's sum, L1,
   pre-summing); the norm-alone cost is no lower than blaze's F.
4. **Best combine half for the down-core design: batched rsqrt (E2b P0, 21 ns a route) + rmsnorm's DEST-scalar
   multiply (R2t): +35 + 21 = ~+56 ns a row (fp32 DEST, HiFi4), +16 + 21 = ~+37 (bf16), ~+20 at HiFi2: 0.2-0.7% of
   the budget**, slightly under E2b's T (bcast_col_dest_reuse: +81 / +31). Per-row rsqrt from a ready sum (R2s, +119 / +57)
   is also cheap, but the sum is 32 down-core partials: adding them per row on the FPU (R2p) costs +0.3 us a pass
   (+0.6 us a row in fp32 half sync, which sums twice). So: stack the trailers' partials 32 routes to a tile, P0 once,
   then R2t per row.

## Dead ends / traps

- `mul_reduce_scalar_chunked_tile`: correct but +2.25 us a row (vs +0.96 one-tile); its full-tile SFPU fill/add per
  batch and per-tile products are the cost. Only of interest for bf16 DEST accuracy (one-tile accumulation there rounds
  the running sums to bf16: -6e-3 vs -2e-3).
- Multi-tile rmsnorm calls on Bfp8_b (int8 wire) rows: garbage (1e38) in R1o/R1c/R2s int8; per-tile calls (R2s1) are
  correct, ~+100 ns a row of call overhead. Not root-caused (the unpack MOP walks N tiles by Z increments).
- R1h (fp32 half sync): needs the scalar in a CB for sections 2/3 (the round trip comes back), 3 sections, +1.14 us.
- A `static_assert` in a non-taken `if constexpr` branch of `kernel_main` fires (non-template): use comments.
- No hangs; every run slow dispatch (the g variants hung under fast dispatch in E2b; not retried).

## Not done

- R1 with mixed fidelities (`mul_reduce_scalar_tile_fidelity` HiFi2 sum + HiFi4 apply).
- R1 on Bfp8_b / fp8 rows (needs per-tile calls, or the dequant for fp8).
- Stacking 32 trailers into the partials tile on a data-movement core, and P0 + R2t on a real accumulator loop.
