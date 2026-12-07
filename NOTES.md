# Task #1449 notes (ErosMax colour gain over the first frames)

Rule: /home/smarton/fasth3/private/erosmax-colour/RULE.txt (never rewritten; dated addenda only).
Scripts: tt-project/t1449/ (this worktree; the chain runs from here). Data: /home/smarton/fasth3/data/t1449
(rows/, out/<label>/, tree-<sha>/; recorded as machine change #7928). Measure: tt-project/t1449/sat1449.py.

## State (14:50 PST 12-07)
- Steps 1, 2 done. Step 3 (cause): CPU splits 1-3 posted. Device job A: broker job 652 (chain `ja`) failed in 1.0 s
  (first error line `T1449_INPUT missing .../worktrees/t1140-land/ttnn/ttnn/_ttnn.so`: another task was rebuilding the
  shared build tree). Resubmitted 14:15 PST as chain `ja2` = broker job 676 (label v1t); log and rc in the run folder
  of run 5322 (`ja2.log`, `ja2.rc`). Its post step writes rows/dev-v1t.{txt,jsonl}.
- Driver and job script changed after the submit, swapped in by rename before 676 started (a job copies the driver
  at its start): arm `2i` (the refine alone under this label, from the hand-off latent `.up.npy` of the same token's
  2x clip of label v1t; under v1t itself from v1to), 5 s tokens (`ex4s-5-f8-2x-s44`; 2x, 2p, 2i only), labels
  v1ta / v1tf / v1ts (AGMM accurate / FF-up HiFi2 / SDPA HiFi2 alone; QKV is HiFi2 as served).
- `tt-project/t1449/plan-v1t.txt` overrides the plan of every v1t job (line 1 plan, line 2 optional): replace or
  remove it before the next v1t job.
- Nothing changed in the pipeline yet (no code commit).
- Order o591 (14:14 PST: builds and precompile at nice 19 with a low job count; VBench to the Beanfield hosts): this
  task starts no build, precompile or scoring; the fix tree is a source copy over the shared build (prep1449.sh).

## Findings so far (chroma magnitude / the picture's TV-range copy, frame minus a 16 px border)
- Offset at frame 0 in every ErosMax arm, one pass too: 1.03-1.05 (HSV S reads about 1.10 on the same frames).
  The authors' code on CPU reads the same level. TT Console's LightX2V sits at 1.00.
- Rise after frame 0 only in two-pass clips: frame 0 1.05 -> 1.09-1.12 by frame 4-16, mostly on U. Not in the small
  pass (its decode `sl` is flat), not the sampler (LCM and Euler alike), not the first-latent hold, not the small size.
  Refine denoise 0.5 removes it but misses C2, C3, C4 (#1431's rows). 12 small forwards make it larger.
- In served clips the ramp over frames 1-10 is serving's frame-0 pin fading out over this level.

- 10 s device clips of task 1380 on disk (rows/t1380.txt; /home/smarton/fasth3/private/blur-textonly/t10/clips,
  seeds 44 42 43, 8+3 LCM, chroma/picture at frames 0 | 8 | 16): picture in the prompt 1.056 1.047 1.049 | 1.098 1.084
  1.087 | 1.107 1.084 1.095; text-only 1.054 1.053 1.051 | 1.099 1.107 1.107 | 1.107 1.106 1.116; text-only with every
  matmul switch at full fidelity 1.034 1.030 1.032 | 1.054 1.055 1.053 | 1.059 1.050 1.058 (23.98 s against 14.19 s).
  So the prompt is not the cause; the speed defaults carry 2 points of the frame-0 offset and about half of the rise
  (+4.5-5.5 points by frame 8 as served, +2.0-2.5 at full fidelity). Which switch, and whether in the refine: 2i arms.
- Coordinator 13:55 PST (task 1448's face job): on a close-up face every arm reads 2-3 % over the picture and two-pass
  reads 0.99-1.00 of one pass: the rise depends on the scene. Check the fix candidate on those clips too (read only:
  /home/smarton/fasth3/private/fast-vs-full/headturn/face/clips).
- What changes with the clip length in the refine, from code (10 s = 243 frames = 72 latent frames; 5 s = 124 = 37):
  nothing in the recipe (refine sigmas from steps and denoise only, scheduler.py `refine_sigmas`; shift fixed 12; the
  step cache is off for these jobs, policy.py `step_cache_default`; fidelity from the load switches at every length;
  the first-latent hold by canvas size). Rounding order only: AGMM to_out and ff2 blocking by rows per device
  (agmm_config.py table, mmrs_config.py). The upscaler pads 37 frames to 40 over the 8 mesh columns (masked), 72 need
  none (latent_upscaler `chip_shapes`, `pad_frames`). VAE: chunk 0 = latents 0-6 at both lengths, 7 against 14 chunks.
  The prompt: `PROMPT_TEXT_ONLY` lists 8+8+3 LCM at any length (4+4+3 at 10 s only); the driver sends
  MINIMAX_H3_PROMPT_KEYFRAMES=0 on every arm. The start noise is drawn for the whole clip, so 5 s is another sample.

## Job A = broker job 676 (label v1t, hedgehog seed 44, 10 s 1344x768)
Plan `ex4s-10-f8-2x-s44`: as served 8+3 LCM with extra decodes: u (hand-off latent), pm/ps/pw/pk (final latent
matched to the small pass's latent: mean / mean+std / low band / mean + frame-0 offset). Optional, in order: 2q
bicubic, 2c/2g denoise 0.2/0.4, f8r1/f8r2 1 and 2 refines, 2z/2y pre-refine match, the 5 s arm, 2x seeds 42 and 43,
plain 2p.

## Next
1. When `ttp detach --check <run 5322>/ja2.rc` passes: read rows/dev-v1t.txt, latent statistics from
   <name>.{small,up,lat}.npy (tt-project/t1449/lat1449.py), the renoise record in <name>.json; post
   `ROWS erosmax-colour cause` (which part, frame-0 offset or rise, each arm removes; `du -sh` of the data folder).
2. Next jobs, one in line at a time (chain1449.sh; T1449_CAP by env when more than 6 ran): label v1to with
   `ex4s-10-f8-2x-s44,ex4s-10-f8-2i-s44` (2i needs out/v1t/v1t-ex4s-10-f8-2x-s44.up.npy); label v1t job B with the
   fast first+last recipe (`ex4fl-10-f3r1-2n-s44`, 2w/2v) and the seeds left; v1ta / v1tf / v1ts with 2x + 2i only if
   the all-off refine removes the points.
3. Fix candidates: post-refine or pre-refine match of the latent to the small pass's per channel and latent frame
   (no seconds); a fidelity switch on the refine alone (seconds: C7 allows 0.3 s). Fix in
   models/tt_dit/pipelines/minimax_h3/, CPU test, `ttp checks`, device test under label v1th (prep1449.sh <sha>;
   HEAD.sha beside the scripts), rows, landing, reply to sulphur (note e60ec25e985b0916).
