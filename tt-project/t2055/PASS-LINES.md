# Task 2055 pass lines: ErosMax fast 3 + 1 and 3 + 2 against the web default 8 + 3 (same noise, seeds 42-44)

Written 22:11 PST 12-16, before any clip of this task exists and before any job was sent. Never rewritten after a clip is open.
Order: message id 7046 ('Use the same noise, seeds 42-44, the same start-picture case and the same picture, background and
sound lines against 8+3.'). The lines and bars below are task 2040's, copied unchanged from tt-project/t2040/NOTES.md lines
7-42 (its Rule of 19:29 PST 12-16), with only the sides renamed. What this task adds is marked "added".

Request: task 2040's request unchanged: ErosMax (EROS_MAX_V1_TURBO, file v1t), first + last pictures (home.png as both, the
long prompt of /home/smarton/fasth3/data/t1912/in with its spoken line), 10 s, 1344x768, first pass 896x512, the same noise
per seed in every arm (one process, one job, one box).
arm = fast31 (the Fast checkbox as served: 3 small + 1 full forwards, Euler) or fast32 (the fast recipe with 2 full forwards
and nothing else changed: 3 small + 2 full, Euler);
reference = the 8 + 3 as-served arm (8 small + 3 full, LCM) of the SAME job, same seeds 42-44, same noise and pictures.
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
  as served's seed spread. (Hair band = hair scale, Laplacian = edge scale.)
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
Nothing lands from this task: the table is for the user to choose from.

## Added by this task's spec (not in task 2040's rule; written at the same time, before any clip)
- Sound noise (added): the track's floor (pic reader's 'floor dBFS') per seed not above as served's by more than as served's
  seed SD of the floor, and never by 3 dB or more.
- Words (added; the prompt has one spoken line, "Stop it, you're gonna make me... no, I'm already blushing!"): the share of
  the line's words understood (faster-whisper, the reader of tasks 2003 and 2047) per seed not below as served's by more
  than one word of the line; words that are not in the line are reported per seed. If the reader cannot run on a CPU host
  of ours inside this task, the row says so and the line is not judged.
- Each fast arm has fewer forwards than the reference by design, so PSNR / PCC against 8 + 3 says how far the clip is
  from the web default's clip, not whether it is worse: it stays a first-pass row.

## The look rule (in motion, on the side-by-side pairs: 8 + 3 left, arm right, about 1280 px wide, each watched whole)
Written before any clip. Per seed, the arm is compared with 8 + 3 on the same seed; a finding counts only if 8 + 3 lacks it.
- Seam: a straight line or step in brightness, colour or sharpness that stays at a fixed place of the frame (a tile or
  chunk edge of the decode, the join of the upscaled first pass) for 3 frames or more, or a jump in time at a fixed frame
  number (a temporal chunk join: the picture steps in brightness, position or detail from one frame to the next).
- Artifact: a shape that is not in the scene and not in 8 + 3: grid or checker pattern, colour blotch, ghost or double
  edge, banding in a smooth area, a smear behind motion that does not clear within 3 frames, broken hands, face or teeth
  that 8 + 3 renders whole, text or poster lettering that 8 + 3 keeps readable and the arm does not.
- Swim: a part of the still background (shelf, posters, string lights, bedding) that slides, breathes, warps or boils while
  the camera is still; judged on the left-background 2x crop in motion and backed by the background-stability ratio.
- Texture loss: skin, hair, knit or plush that is visibly smoother, waxy or blurred at 2x against 8 + 3 on the same frame
  (frames 8, 24, 120 and the worst frame), or detail that is sharp on frame 0 and washes out within the first 8 frames
  more than in 8 + 3.
- Also named when seen, each with its seed and frame: flicker of the whole frame, a brightness or colour step in frames
  1-8, the last frame not meeting the last picture, lip motion that does not follow the spoken line.
A look finding on any seed is a miss for that recipe and is written with seed, frame number and the crop file that shows it.

## Arm names in the job (added 22:26 PST 12-16, before any clip; no line changed)

- The job's cells `fast31a` and `fast32a` are the arms `fast31` and `fast32` of this file (the driver does not
  export an arm whose name ends in 2). `srv` is 8 + 3 as served, the reference.
- One more arm, `fast32r`, is judged under the same lines: 3 + 2 run the way 3 + 1 is served (the colour step
  `MINIMAX_H3_REFINE_COLOR=const` and the refine pass's sound). On the serve-line tree 3 + 2 Euler is in neither
  table of policy.py, so `fast32a` returns the first pass's sound and has no colour step; no request key gives it
  the refine pass's sound. `fast32r` is not servable from request keys alone: it would need a row on ltx-rt.
