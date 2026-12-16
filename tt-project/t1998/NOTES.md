# Task 1998: ErosMax web default first + last 10 s (8 small + 3 full LCM, device LCM step on): beyond-list arms against as served

Rows and look pairs only. Nothing lands, no default changes, nothing goes to sulphur. The owner's agent looks first (message id 6732).

## Rule (written 11:54 PST 12-16, before any clip of this task exists and before any job was sent; never rewritten, message id 1701)
The lines and bars are task 1971's for its LCM cells (tt-project/t1971/NOTES.md lines 7-15, read as its lines 574-580 fix them,
and its forwards lines 342-359 for the lines the first list lacks), with the sides renamed:
arm = one of sol3 (Sol on the 3 full forwards), qkv (to_qkv lofi), sol3qkv (both), and any further arm a job adds;
reference = the as-served arm of the SAME job (dense full forwards, serving's env), same seeds 42-44, same noise and pictures.
Every line is arm minus as served, read against as served's own seed spread over seeds 42-44:
- VBench subject, background and motion: the arm's mean of each dimension not below as served's mean by more than as served's
  seed SD of that dimension; a line within 0.002 of its bar is rescored (all rows of this task are CPU-scored anyway while
  yyz2-c21u08 is down).
- Background stability (the background-stability measure, bg.left.swim_mean): ratio arm / as served per seed inside
  1 +- twice as served's seed spread (SD / mean), never over 1.25. A cell that swims does not ship (message id 1532).
- Still-pixel flicker with its own mask (judge line 'flicker h3 (own mask)'): arm per seed not above as served by more than
  as served's seed SD.
- Still-quarter flicker on the common mask (flk line 'flick1923 still quarter'): arm per seed not above as served by more than
  as served's seed SD.
- Detail and hair band at frames 0 / 8 / 24 (and 120) against the start picture: arm not below as served by more than as
  served's seed spread.
- Luma at frames 0 / 8 / 24 / 120 against the start picture, and the last frame against the last picture (raw clips): the
  arm's offset not larger than as served's by more than as served's seed SD; last-frame PSNR against the last picture not
  below as served's by more than 0.5 dB a seed.
- Head shift in frames 1-8: the arm's largest luma shift against frame 0 not above as served's by more than 1.0 grey level.
- Sound: loudness within 1 LU of as served per seed, no new clipping.
- Look: worst frame of each pair (lowest frame PSNR) and the 2x crops of a still background region and of the subject: no
  seam, tile edge, banding, smear, shimmer or artifact that as served lacks; visibly softer texture at 2x is a miss.
- PSNR / PCC against as served: a first pass only; a miss is a row, never a drop.
Counting (message id 6722): a line misses on a seed when it is over its bar there. An arm's lines HOLD when no line misses on
more than one seed and no miss is at 1.5 times its bar or more; a single-seed miss under 1.5 times its bar is a letter miss:
it is reported with its bar and ratio and does not turn the arm's lines to missed. Background outside its limits on any seed,
or a look miss on any seed, is a miss whatever the other lines say.
Each miss is reported with its bar and its ratio. Luma lines are read on raw clips; the serving host corrects them for users.
This task gives rows and pairs only: no verdict here lands anything.
