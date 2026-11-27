# t765: idle gaps and CCL matmuls in the 10Eros-Max denoise step (order o93, user #971)

Research only, no code change, no device job (2026-11-26 20:10 PST, run 2935). Sources, all read-only:
sulphur #6813 (HyperFlow, blx04 at 160 W, 1344x768, untraced, legacy device profiler drained after every
block of step 4: /home/smarton/sulphur/t6813/out/<cell>/progs.jsonl), FastH3 #697 (10Eros, served env,
streaming profiler, no drains, blx06 job 702: t697/NOTES.md 276-335), #721 (LoFi FF up / to_qkv A/B on
10Eros 10 s, t721/NOTES.md), origin/ltx-rt 1f6fc2948dfa. Scripts here: span765.py (idle by zone),
posgap765.py (idle before each block position), skew765.py (cross-chip skew).

## Idle: sulphur's 9-14% "gap" is not device idle
Sulphur's gap = median wall of the unprofiled steps minus the kernel sum of the drained step 4. #697's
undrained streaming profile of 10Eros on the same untraced 4x8 path shows step wall 2.246-2.251 s against
device 2.237-2.243 s: device spans cover the wall within 0.4%.

| cause (per step) | 6 s ms | 10 s ms | share of 10 s step (2.18 s) | source |
|---|---|---|---|---|
| op-to-op idle inside the 50 blocks | 21.2 (16.8 of it before concat_heads, 336 us per block, 6 s only) | 5.5 | 0.3% | span765/posgap765 |
| of which the host sync before each AGMM (p10 22 us, p21 8-14 us, p16 0.5 us) | ~1.6 | ~1.9 | 0.1% | posgap765 |
| step prologue before block 0 | 8.2 | 8.1 | 0.4% | span765 |
| step epilogue after block 49 | 2.1 | 6.0 | 0.3% | span765 |
| between steps (sync, loop, upload_levels) | - | 3-9 | 0.3% | #697 wall minus device |
| cross-chip skew, slowest chip per block minus mean (inside ring SDPA / to_out spans, not idle) | 47.8 | 60.8 | 2.8% | skew765 |
| rest of sulphur's gap: normal steps slower than the drained one (HyperFlow-specific or clock under 160 W; not host idle per #697) | ~50 | ~220 | 10% | remainder |
| profiler drains (artifact, step 4 only) | 1626 | 1657 | - | span765 |

Real idle: about 20-30 ms per step = 0.16-0.24 s per 8-step 10 s clip, all of it together (6 s: 35-41 ms/step, 0.28-0.33 s per 6 s clip, half of it the concat_heads stall below). Tracing or
persistent CCL buffers could win at most that (denoise tracing measured no gain earlier). Under 0.3 s: no spec.
For 10Eros itself (plain 6 s, 1.14 s/step per sulphur's update) the wall-minus-kernel is only ~0.06 s/step
against HyperFlow's 1.076 s kernel sum; sulphur is profiling HyperFlow's extra time (~23:00 PST).

## CCL matmuls (10 s, 9216 rows per chip, per step, mean chip)
HiFi2, fp32 dest acc on, packer L1 acc, 2x2 subblocks (Blackhole has only ACCURATE pins in agmm_config.py;
the BALANCED fp32-off pins exist for Wormhole only). FPU floor assumes 1024 MAC/cycle/core at HiFi2, 108
worker cores, 1.35 GHz.

| op | GMAC/call | sulphur ms/step (ms/call) | #697 ms/step | TMAC/s per chip | % of HiFi2 FPU peak | HiFi2 floor ms/step |
|---|---|---|---|---|---|---|
| AGMM FF up 9216x5376->7168 (SwiGLU) | 355 | 189 (3.79) | 215 | 94 | 63% | 119 |
| AGMM to_qkv 9216x5376->5376 | 266 | 144 (2.90) | 167 | 92 | 62% | 89 |
| AGMM to_out 9216x7168->1344 | 89 | 107 median, 78-158 by chip (2.13) | 128 | 57 (fastest chip) | 38% | 30 |
| matmul+RS FF down 9216x3584->5376 | 178 | 87 (1.73) | 99 | 103 | 69% | 60 |
| total | | 527 (24% of step) | 609 | | 56% | 298 |

6 s per step: FF up 135, to_qkv 96, to_out 59, FF down 59 ms (349 ms).
- The gather is not the limit: FF up receives 74 MB per chip per call, 20 GB/s over 3.8 ms, well under
  2 links of fabric. #721: LoFi cut FF up only 21% (4.31 -> 3.39 ms) though FPU work halves, so at LoFi it
  runs at 35% of FPU peak: the AGMMs are bound by unpack/pack, like Wormhole's (PR #65906 diagnosis).
- to_out absorbs ring-attention skew (78-158 ms by chip): an attention issue (#764), not a matmul one.

## Ranked fixes (10 s, 8-step clip; gains are upper bounds unless measured)
1. Blackhole BALANCED AGMM pins: fp32 dest acc off and 8-tile subblocks (2x4 ff1, 4x2 to_qkv) for FF up and
   to_qkv, arms for to_out and FF down. Unpacks per tile-MAC 1.0 -> 0.75: up to 83 ms/step = 0.66 s per 10 s
   clip (0.46 s per 6 s clip), likely 0.3-0.5 s. Not bit-identical (bf16 Dst). Wormhole PR #65906: "no
   noticeable degradation", 1.5% e2e there. Effort: small code (pin table entries) plus one sweep. Spec 1.
2. LoFi FF up and to_qkv (flags ready on local branch b720/t721-flags, 93954fddefc): measured by #721 on
   10Eros 10 s: -44/-46 and -28/-37 ms/step = 0.58-0.66 s per 8-step 10 s clip. Shelved by #721 at 4 steps
   (0.18 s) and on PSNR, which #721 itself calls weak evidence. Quality risk higher than fix 1; may overlap
   with it (both relieve the same matmuls). Spec 2, run after spec 1 lands.
3. Cross-chip skew (61 ms/step drained, up to 130 ms/step in #697): ring-attention speed differs by chip;
   attention scope, passed to #764 as data, not specced here.
4. Idle removal (tracing, persistent CCL buffers, no per-AGMM sync, prologue/epilogue): at most 0.16-0.24 s
   per clip together. Below the bar.
5. 6 s only: 336 us idle before concat_heads every block = 17 ms/step = 0.13 s per 6 s clip; cause unknown
   (host stall after ring SDPA at the shorter length). Below the bar.
