# t768: token grouping for Sol (step 1, go/no-go) — NO-GO

Run 3116, 2026-11-27 07:08-07:45 PST. CPU only; no device job was submitted and no model code was changed.
Coordinator update 07:33 PST: wrap up, no build or device job (task 767's bound; the op's fixed part is task 820).

## Verdict

No-go. Reordering the video tokens inside each shard does not lower Sol's kept-block density at equal
attention-output error by the 15% the spec asks for, and whole 256-token K pieces are not skipped more often.

- Best fixed order (Hilbert curve): density at raster's error -4.6% at 10 s (7 dumps), -5.1% at 6 s (4 dumps).
  4x4x4 cubes: +1.0% / +1.5%. 2x4x8 cubes: +0.7% / +3.9%. The sign changes by layer: layer 0 gains (up to -32%
  with 8x8 in-frame tiles), layers 36 and 48 lose (up to +31%). One permutation at transformer entry serves all layers.
- At tau 1.0 the density hardly moves with the order (0.235-0.238 at 10 s): the rule keeps the upper tail of the
  block scores whatever the blocks are.
- Whole-piece skips: (Q block, K piece) pairs skipped 60.9% in raster, 55.6-63.0% in the fixed orders. K pieces
  that no Q block of a shard keeps (what task 767's reader change could skip): 6.7% per head in raster, 3.6-4.3%
  reordered, and 0.0% across the 14 heads of a chip in every order.
- Kept blocks per used piece: 2.38 raster, 2.02-2.43 reordered (4 is the most): no clustering gain.
- Upper bound, a data-driven order built per layer from that layer's K (`sem`): -27.8% (10 s), -23.2% (6 s).
  The same order built from layer 0 and used at later layers (`sem0`) is worse than raster (+11% / +15%). So the
  gain needs a clustering and a gather in every layer, which a permute at entry cannot give (SVG2 pays over half
  of attention time for its k-means when cold).

## Size of what is on the table (cost model of tasks 767 and 777, 10 s)

A chip holds 150 x 1200 x 14 = 2.52 M (Q block, K block) pairs; 100k kept blocks cost 0.73-0.82 ms per call.
- Hilbert, -4.6% of 0.235: 27k fewer kept blocks, 0.20-0.22 ms of the 11.7 ms call (1.8%), about 10 ms of the
  1414 ms step (0.7%), at most 0.08 s of the 8.66 s clip at 8 steps and 0.03 s at 4 forwards (3 sparse steps).
  This is smaller than the layer-to-layer spread of the measurement.
- Per-layer data-driven order, -27.8%: 165k fewer kept blocks, 1.2-1.35 ms per call (10-12%), 58-65 ms per step
  (4-4.6%), at most 0.5 s per 8-step clip and 0.2 s at 4 forwards, before the cost of clustering and gathering in
  48 layers, which is larger.
- 6 s (96 x 768 x 14 = 1.03 M pairs per chip, 5.46 ms call, 774 ms step, 4.62 s clip): Hilbert -5.1% of 0.239 is
  12.6k blocks, about 0.1 ms per call, 5 ms per step, at most 0.04 s per clip.
- Task 767's earlier bound (perfect K-side clustering is worth at most 0.9 ms of 11.7, 8%) stands: the measured
  clustering change is nil.

## Method

- Input: task 764's device dumps of post-RoPE Q and K at Sol tau 1.0 (`/home/smarton/fasth3/data/t764/masks/f243`
  and `f158`, `qk_sol_tau1.0_step{1,5}_layer*.pt`): 8 ring shards x 14 heads x rows x 128. 10 s: 9600 rows per
  shard (150 blocks), 843 prefix tokens, 72 latent frames of 42 x 24. 6 s: 6112 rows (96 blocks), 559 prefix tokens,
  47 frames. Layout checked on the data: K is most alike at lags 42 and 1008, weakest lag-1 link at x = 41.
- `order768.py`: Sol masks by the rule of `sol_prepass.py` (pooled 64-token blocks, tau = mean + beta*sigma, band
  +-1, sink columns, block 0 per shard, dense prefix queries, full K blocks only). In raster order they match the
  device masks of task 764 in 99.6-99.9% of entries.
- Orders: the video tokens of each shard are sorted and cut into blocks of 64; prefix and padding stay in place, no
  token changes shard. `c444`, `c248`, `c188`, `c842` are cubes of frames x rows x columns; `hilbert` is a 3D
  Hilbert curve; `sem` is a balanced principal-direction bisection of that layer's K over all 14 heads; `sem0` is
  the same built from layer 0 of the same step.
- Error against dense: 512 sampled video Q tokens per dump x 14 heads, attention over all K tokens, skipped blocks
  as one pooled column of weight len (as the kernel has them). No V was dumped, so K stands in for V; the error is
  the relative L2 of sum(p_i k_i). `lost mass` is the dense attention mass in skipped blocks.
- Equal error: tau is swept 0-3 per order; `density at raster's error` is the density at the tau where the order's
  error equals raster's at tau 1.0. The structure columns are at that tau.
- Density here counts real Q blocks and full K blocks only, so raster reads 0.235 where task 764 reported
  0.201-0.228 over the whole array.
- Limits: 7 of 10 dumps at 10 s and 4 of 10 at 6 s (one more 10 s dump may be appended by the runner); per-dump
  equal-error figures are noisy (see the ranges); no device run, no V.

Rerun: `tt-project/t768/run768.sh f243:5:24 ...` (resumes from `/home/smarton/fasth3/data/t768/rows.jsonl`), then
`python tt-project/t768/agg768.py`.

## Tables (agg768.py)

### 10 s (f243), mean of 7 dumps: step1_layer0, step1_layer24, step5_layer0, step5_layer12, step5_layer24, step5_layer36, step5_layer48
| order | density tau 1.0 | error tau 1.0 | lost mass tau 1.0 | density at raster's error | change | range over dumps | kept run | (Q block, K piece) pairs skipped | K pieces no Q block of a shard keeps (per head / all 14 heads) | kept blocks per used piece |
|---|---|---|---|---|---|---|---|---|---|---|
| raster | 0.235 | 0.078 | 0.244 | 0.235 | +0.0% | +0.0% .. +0.0% | 3.88 | 60.9% | 6.7% / 0.0% | 2.38 |
| c444 | 0.237 | 0.078 | 0.229 | 0.238 | +1.0% | -6.4% .. +13.6% | 3.51 | 58.8% | 3.7% / 0.0% | 2.27 |
| c248 | 0.237 | 0.077 | 0.241 | 0.237 | +0.7% | -14.3% .. +14.8% | 2.95 | 56.1% | 3.6% / 0.0% | 2.12 |
| c188 | 0.238 | 0.075 | 0.243 | 0.229 | -2.2% | -32.0% .. +30.8% | 2.78 | 55.6% | 4.3% / 0.0% | 2.02 |
| c842 | 0.235 | 0.082 | 0.230 | 0.253 | +7.3% | -4.0% .. +30.2% | 4.06 | 59.2% | 3.6% / 0.0% | 2.43 |
| hilbert | 0.235 | 0.075 | 0.222 | 0.225 | -4.6% | -17.1% .. +16.2% | 3.62 | 63.0% | 3.8% / 0.0% | 2.39 |
| sem | 0.242 | 0.058 | 0.187 | 0.169 | -27.8% | -54.2% .. +15.9% | 2.70 | 69.1% | 8.1% / 0.0% | 2.13 |
| sem0 | 0.233 | 0.080 | 0.225 | 0.258 | +11.1% | -11.3% .. +44.0% | 2.68 | 53.1% | 3.3% / 0.0% | 2.16 |

Per dump, density at raster's error (raster value, then each order's change):
- step1_layer0: raster 0.244; c444 -6.4%, c248 -14.3%, c188 -28.1%, c842 +10.1%, hilbert -17.1%, sem -52.4%
- step1_layer24: raster 0.233; c444 -2.8%, c248 -1.5%, c188 -2.6%, c842 -4.0%, hilbert -6.3%, sem -39.9%, sem0 +2.0%
- step5_layer0: raster 0.238; c444 -3.4%, c248 -12.9%, c188 -32.0%, c842 +30.2%, hilbert -11.7%, sem -54.2%
- step5_layer12: raster 0.238; c444 +4.0%, c248 +0.8%, c188 +0.1%, c842 -2.9%, hilbert -5.5%, sem -16.6%, sem0 -11.3%
- step5_layer24: raster 0.227; c444 +4.4%, c248 +6.5%, c188 -0.6%, c842 +1.8%, hilbert -0.2%, sem -22.5%, sem0 +1.6%
- step5_layer36: raster 0.247; c444 +13.6%, c248 +11.8%, c188 +16.6%, c842 +14.3%, hilbert +16.2%, sem -24.8%, sem0 +19.2%
- step5_layer48: raster 0.220; c444 -2.5%, c248 +14.8%, c188 +30.8%, c842 +1.5%, hilbert -7.7%, sem +15.9%, sem0 +44.0%

### 6 s (f158), mean of 4 dumps: step1_layer24, step5_layer0, step5_layer24, step5_layer48
| order | density tau 1.0 | error tau 1.0 | lost mass tau 1.0 | density at raster's error | change | range over dumps | kept run | (Q block, K piece) pairs skipped | K pieces no Q block of a shard keeps (per head / all 14 heads) | kept blocks per used piece |
|---|---|---|---|---|---|---|---|---|---|---|
| raster | 0.239 | 0.081 | 0.220 | 0.239 | +0.0% | +0.0% .. +0.0% | 3.56 | 59.3% | 6.2% / 0.0% | 2.33 |
| c444 | 0.244 | 0.081 | 0.205 | 0.242 | +1.5% | -6.0% .. +11.7% | 3.16 | 56.1% | 2.9% / 0.0% | 2.19 |
| c248 | 0.244 | 0.082 | 0.216 | 0.247 | +3.9% | -8.4% .. +16.2% | 2.85 | 53.8% | 3.0% / 0.0% | 2.12 |
| c188 | 0.245 | 0.078 | 0.214 | 0.236 | -0.5% | -26.1% .. +24.8% | 2.67 | 53.8% | 3.9% / 0.0% | 2.02 |
| c842 | 0.242 | 0.081 | 0.198 | 0.241 | +0.6% | -18.8% .. +14.6% | 3.35 | 58.0% | 2.8% / 0.0% | 2.27 |
| hilbert | 0.242 | 0.078 | 0.198 | 0.226 | -5.1% | -19.6% .. +3.1% | 3.21 | 61.6% | 3.2% / 0.0% | 2.33 |
| sem | 0.246 | 0.060 | 0.169 | 0.181 | -23.2% | -50.7% .. +16.1% | 2.53 | 65.5% | 6.4% / 0.0% | 2.06 |
| sem0 | 0.240 | 0.087 | 0.206 | 0.269 | +14.6% | -0.3% .. +43.2% | 2.60 | 50.9% | 2.4% / 0.0% | 2.16 |

Per dump, density at raster's error (raster value, then each order's change):
- step1_layer24: raster 0.242; c444 +1.2%, c248 +1.1%, c188 -1.7%, c842 -1.9%, hilbert +0.5%, sem -34.5%, sem0 +1.0%
- step5_layer0: raster 0.249; c444 -0.6%, c248 -8.4%, c188 -26.1%, c842 +14.6%, hilbert -19.6%, sem -50.7%
- step5_layer24: raster 0.235; c444 +11.7%, c248 +16.2%, c188 +0.9%, c842 +8.6%, hilbert +3.1%, sem -23.6%, sem0 -0.3%
- step5_layer48: raster 0.228; c444 -6.0%, c248 +6.8%, c188 +24.8%, c842 -18.8%, hilbert -4.6%, sem +16.1%, sem0 +43.2%
