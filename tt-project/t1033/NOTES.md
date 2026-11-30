# t1033: card two-pass workflow on 10Eros-Max v1.0 Turbo (look and measurement, no_push)

Times are PST (America/Los_Angeles). Started 21:54 PST 2026-11-29.

## The 'face holds' rule (written 22:06 PST 11-29, before any crop of this task was rendered or opened)

The look is by AI (this worker) on stills: the 2x crops of the seated person's face over frames 150-155 of each
seed-6 clip (six frames, the same crop box for every arm). It is the same rule task 1030 wrote, so the two tables
can be read together.

- `face holds: yes` only when, in all six frames, the face reads as one face (two eyes, a nose and a mouth in their
  usual places), its features keep their place and shape from frame to frame, and the skin is not broken into dots,
  grain or patches that change from frame to frame.
- `no` when any of the six frames fails one of these.
- soft but stable (blurred, low detail, same in all six frames): `yes (soft)`.
- too small or turned away to tell: `cannot judge`.
- Old case 4 (animated animals) has no person: the same rule on the main animal's face over the same frames, worst
  frame decides; it is given as a second column and never overrides seed 6.
- The shimmer number is reported beside the look and never changes a yes or no.
- 'best arm' in CARD.txt: the arm whose seed-6 face holds (`yes`, not `yes (soft)`) and whose shimmer on both prompts
  is below the dense single pass at 4 forwards (0.163 on seed 6); among several, the lowest render seconds. `none`
  when no arm's face holds. First read only: one seed a prompt.

## Goal 1: what the card's workflow does after the small first pass, beside our handoff (22:06 PST)

Sources (copies read: /home/smarton/fasth3/data/t1030/card/, fetched by task 1030):
- Card: https://huggingface.co/TenStrip/10Eros-Max (README at commit a1da02c5), section "v1.0": "Samples LCM/simple,
  8-12 steps with 10% VSA sparsity or 13% SLA sparsity on all blocks with start at 0.2. Using an upscale pass like
  in the workflows is still optimal but single pass is better than the beta7 version. First pass MP resolution
  around 0.4-0.6 will produce better quality."; section "beta_7": "12/3 shift, 8 step Euler/Simple or Er/SGM".
- Workflow: https://huggingface.co/LokkenJP/TenEros_Max_optimized_learned/tree/main/SampleWorkFlowTwoPassOptimized
  (commit c4def578), file `Previous Hybrid ErosMax/H3_Turbo_2Pass_ErosMax_v1_simple_v4b.json`; node numbers below
  are that file's (printed with wfdump.py).

| | card's workflow | ours (`_denoise_lowres`, ltx-rt 4dd5215c522c) |
|---|---|---|
| first pass | 8 steps, sampler lcm (#18), scheduler simple, denoise 1 (#24), shift 12 video / 3 audio (#38): run to the end, a finished small video | the first k forwards of the one 4- or 8-forward shift-12 schedule, Euler; the k-th lands on sigma 0 in one jump (`window(0, k, to_clean=True)`), so the small pass is cut short, never finished |
| first-pass size | workflow default 0.3 MP (#20; 1 MP = 1024x1024); card text 0.4-0.6 MP; workflow note: 'try 0.4 or 0.5 MP' | 896x512 = 0.46 MP |
| upscale | of the LATENT, by a learned 2D upscaler (#26 MinimaxH3LatentUpscalerNode2D, minimax_h3_latent_upscaler_2d_conv_v1_fp16, sharpness 1), to the target of #23 = 1 MP at the first pass's aspect, multiples of 32. Factor a side: 1.83 from 0.3 MP, 1.41 from 0.5 MP | of the latent, trilinear `interpolate` in space only, 1.5 a side (32x56 -> 48x84 latent) |
| re-noise | fresh noise from the same seed node (#31 RandomNoise) drawn at the full-size shape, scaled to the second pass's first sigma | the request's own full-size noise (the small pass started from its low frequencies): `(1 - sigma) * upscaled + sigma * noise` |
| second pass | 3 steps, sampler lcm, scheduler linear_quadratic, denoise 0.3 (#102): the last 3 of a 10-step linear_quadratic list = sigmas about 0.813, 0.618, 0.347, 0 (computed from ComfyUI's stock linear_quadratic formula, threshold 0.025; the 12/3 shift does not enter that list). 'denoise 0.3' is a share of steps, not sigma 0.3 | the rest of the same schedule, Euler, from sigma[k]: 2+2: 0.923, 0.8, 0; 3+1: 0.8, 0; 6+2: 0.8, 0.632, 0; 5+3: 0.878, 0.8, 0.632, 0 |
| forwards | 8 + 3 = 11 | k + rest = 4 or 8 in all |
| sound | the first pass's (#14 fed from #35); the second pass's sound is thrown away | sound keeps stepping on its own shift-3 schedule through both stages |
| attention | BlockSparseAttention vsa, 10% (#100) | dense in these arms (H3_SOL_ATTN=0) |
| after decode | RTX Video Super Resolution 1.3x on pixels (#39), CRF 18, grain 0.005, 24 fps | none (served yuv export) |

Where ours differs most: (1) the small pass is cut after k forwards and its video is a one-jump estimate from a
very noisy state (from sigma 0.973 for 2+2, 0.923 for 3+1 and 5+3, 0.878 for 6+2), where the
card finishes a whole 8-step small video first; (2) the full-size pass restarts at sigma[k] of the same list and
has 1-3 forwards with a last step from 0.632 or 0.8 straight to 0, where the card's has 3 forwards ending
0.347 -> 0; (3) trilinear, not learned, upscale; (4) Euler, not lcm; (5) 4 or 8 forwards in all, not 11.

Extra arm pair in the same job (driver side only, drive_t1033.py; the pipeline file is not touched): `c8p3`: the
whole 8-forward shift-12 list at 896x512 (to clean), our handoff at sigma 0.813, then 3 full-size forwards on
0.813, 0.618, 0.347, 0: the card's two-pass shape. Done by replacing the video sigma list that
`pipeline._build_schedulers` returns for an 11-forward request and setting MINIMAX_H3_LOWRES_STEPS=8. Still ours,
not the card's: trilinear upscale, the request's own noise, Euler, sound on its own 11-forward shift-3 list.

## Goal 2: the one device job (22:14-22:18 PST 11-29)

blx04 broker job 550 (chain1033.sh, run1033.sh, label card), exit 0, one model load (54.8 s), 10 timed clips in
/home/smarton/fasth3/data/t1033/out/4dd5215c522c-card/ (results.jsonl, setup.jsonl). Served weights file, sha256
3b00e4c4ffc1176d81f07b8ff9e317ed82676bf7adbc36359b99a064c6ea0386; dense; video shift 12, audio shift 3; Euler. Each
arm ran one untimed clip first; programs_added 0 in every timed clip; each prompt's noise hash equal across arms.
cells: s6-6p2, s6-5p3, s6-3p1, s6-2p2, ex4-6p2, ex4-5p3, ex4-3p1, ex4-2p2, plus the extra pair s6-c8p3, ex4-c8p3.

## Goal 3: results (written 22:36 PST 11-29; deliverable /home/smarton/fasth3/private/dense-parity-v1t/card-workflow/)

`best arm: none`. Seed 6 (alley) / old case 4 (seed 42); render seconds are the pipeline's wall time (no export),
as arms D (8.91 s) and T (6.73 s) are timed; shimmer by shimmer.py on the served export.

| arm | forwards | render s | with export | shimmer | face holds (AI look, frames 150-155) |
|---|---|---|---|---|---|
| 6+2 | 8 | 9.09 / 9.29 | 9.49 / 9.62 | 0.187 / 0.002 | no / yes |
| 5+3 | 8 | 10.24 / 10.22 | 10.59 / 10.51 | 0.160 / 0.002 | no (the closest) / yes |
| 3+1 | 4 | 5.49 / 5.47 | 5.85 / 5.81 | 0.247 / 0.003 | no / yes |
| 2+2 (arm T) | 4 | 6.77 / 6.68 | 7.15 / 7.12 | 0.186 / 0.003 | no / yes |
| 8+3 (card-shaped) | 11 | 11.99 / 12.55 | 12.44 / 12.87 | 0.147 / 0.002 | no / yes |
| single pass (task 1030's clips) | 4 | 8.91 (D) / 9.46 | | 0.163 / 0.006 | no / yes |
| single pass (task 1030's clips) | 8 | 16.45 / 16.49 | | 0.143 / 0.005 | no / yes |

- Seed-6 shimmer follows the number of full-size forwards (1: 0.247; 2: 0.186-0.187; 3: 0.147-0.160), not the
  small pass. No arm is below the single pass with the same forward count.
- Old clips of case 4 measured again (refs.jsonl): arm D 0.006, arm T 0.003 = today's 2+2 (same detail 11.31).
- Time parts per clip: times.json; CARD.txt has one reconcile line a clip. Steady forward 0.58 s at 896x512,
  1.78 s at 1344x768; set-up 0.13-0.24 s on each stage's first forward; in no named stage 0.07-0.11 s a clip.
- The look files: crops/*_tight.jpg (face alone, enlarged), crops/look_*.jpg (sheets).
- Earlier A/B of the same stage: task 808 (beta7, 6 s, 8 forwards): learned 3D upscaler level with trilinear
  (+0.15 to +0.4 dB), about 290 s a clip on the host CPU. Nothing here contradicts it; the 2D upscaler was not run.
- The card's 2D upscaler (metadata only, /home/smarton/fasth3/data/t1033/hfmeta/): huggingface.co/LBH-123-AI/
  Minimax_h3_latent_Upscaler at 85a01870, Apache-2.0, not gated; fp16 file 364,308,928 bytes, sha256 6e0f3569...,
  262 tensors, 182 M parameters.
- Not done: the learned upscaler, lcm and fresh noise at the hand-off, RTX pixel upscale, sparse attention, a
  decode of the small pass (job 550 kept none), a second seed, a person's look.
- Notes sent: `result: card workflow ...` (22:36 PST) and sulphur inbox fb4745029741a7b8 (note-sulphur.txt).
