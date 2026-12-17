# Task 2040: ErosMax web default first + last 10 s (8 small + 3 full LCM, device LCM step on): the card's 0.3 MP first pass (736x416) against as served

Cell: ErosMax (EROS_MAX_V1_TURBO), first + last pictures, 10 s, 1344x768, 8 small + 3 full forwards LCM, device LCM step on.
As served the first pass is 896x512 (MINIMAX_H3_LOWRES_SCALE=2/3). Order: message id 7001 ('Go ahead with small03 and bf8 by
19:40 as you planned. The same bars and the 11-28 swim rule apply. Measure each one with 10 at once.').

## Rule (written 19:29 PST 12-16, before any clip of this task exists and before any job was sent; never rewritten)
The lines and bars are task 1998's for this cell (tt-project/t1998/NOTES.md lines 4-34), with the sides renamed, plus dynamic
degree, which this task's spec adds:
arm = small03 (the first pass at 736x416 through MINIMAX_H3_LOWRES_SIZE, everything else as served) or ssmall (as served's
896x512 first pass with Sol, the preset's tau 1.13, on the small forwards from 0.2 of the schedule on: forwards 1-2 dense,
3-8 sparse, every full forward dense);
reference = the as-served arm of the SAME job (dense, serving's env), same seeds 42-44, same noise and pictures.
Every line is arm minus as served, read against as served's own seed spread over seeds 42-44:
- VBench subject, background and motion: the arm's mean of each dimension not below as served's mean by more than as served's
  seed SD of that dimension. Scored on the scorer's device backend; a line within 0.002 of its bar is rescored on CPU.
- Dynamic degree: the arm's mean over the seeds not below as served's mean by more than as served's seed SD (0 where as
  served's three clips agree: there a clip that loses its motion is a miss).
- Background stability (the background-stability measure, bg.left.swim_mean): ratio arm / as served per seed inside
  1 +- twice as served's seed spread (SD / mean), never over 1.25. A cell that swims does not ship (the 11-28 rule: 'A speed
  gain that makes the background swim does not ship.').
- Still-pixel flicker with its own mask (judge line 'flicker h3 (own mask)'): arm per seed not above as served by more than
  as served's seed SD.
- Still-quarter flicker on the common mask (flk line 'flick1923 still quarter'): arm per seed not above as served by more than
  as served's seed SD.
- Detail (Laplacian) and hair band at frames 0 / 8 / 24 / 120 against the start picture: arm not below as served by more than
  as served's seed spread.
- Luma at frames 0 / 8 / 24 / 120 against the start picture, and the last frame against the last picture (raw clips): the
  arm's offset not larger than as served's by more than as served's seed SD; last-frame PSNR against the last picture not
  below as served's by more than 0.5 dB a seed.
- Head shift in frames 1-8: the arm's largest luma shift against frame 0 not above as served's by more than 1.0 grey level.
- Sound, by its own quality: loudness within 1 LU of as served per seed, no new clipping.
- Look: worst frame of each pair (lowest frame PSNR) and the 2x crops of a still background region and of the subject: no
  seam, tile edge, banding, smear, shimmer or artifact that as served lacks; visibly softer texture at 2x is a miss.
- PSNR / PCC against as served, audio cosine: a first pass only; a miss is a row, never a drop.
Counting (message id 6722): a line misses on a seed when it is over its bar there. An arm's lines HOLD when no line misses on
more than one seed and no miss is at 1.5 times its bar or more; a single-seed miss under 1.5 times its bar is a letter miss:
it is reported with its bar and ratio and does not turn the arm's lines to missed. Background outside its limits on any seed,
or a look miss on any seed, is a miss whatever the other lines say.
Each miss is reported with its bar and its ratio. Luma lines are read on raw clips; the serving host corrects them for users.
Landing: only an arm whose lines HOLD with no letter miss on background or look lands, alone, on by default for exactly this
cell; a miss lands nothing and the coordinator decides.

## State (append only)

- 19:29 PST 12-16: step 1 from code, no device job: the per-axis size fits as a switch off by default (MINIMAX_H3_LOWRES_SIZE=<w>x<h>
  px, read only with MINIMAX_H3_LOWRES_STEPS), about 25 lines, no new upscaler weights: only _lowres_stage derives the low
  size from one fraction; keyframes, noise crop, packing, the learned upscaler (a scale per axis) and the decode already take
  (height, width). 736x416 = latent 26x46 = 13x23 patches a frame; 48-26 and 84-46 are even, so the low-frequency noise crop
  holds. Tables keyed on the first pass (LCM device step, chroma ramp trim at 896x512) do not list the new size: the arm
  sends MINIMAX_H3_LCM_DEVICE_STEP=1, and the driver lists the chroma cell for its own process.
