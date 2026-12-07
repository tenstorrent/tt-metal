# Task 1429 notes (fast HyperFlow for streaming)

State at 06:20 PST 2026-12-07 (run 5196). No code change on the task branch (notes and drivers only: `no_push`).
Drivers live in the project root, `tt-project/t1429/` (last commit 66597a5d9cc1 on fasth3-opt: wave-2 arms).

## Done
- RULE: `/home/smarton/fasth3/private/fast-hyperflow/RULE.txt` (never edit).
- `ROWS fast-hyperflow S` sent 04:17 PST (`private/fast-hyperflow/ROWS-S.txt`).
- `ROWS fast-hyperflow arms (1/n)` sent about 06:14 PST: small-first arms on the stream clip, hedgehog, seed 44
  (job 517). Table file `/home/smarton/fasth3/private/fast-hyperflow/ROWS-arms.txt` (extend it, same path).
  S 22.57 s; C31 7.93 s but flicker x3.3-4.2, pulse 0.327 against 0.110; C32 10.19 s, C42 11.0-11.8 s, C62 12.87 s:
  flicker +14% to +30% (rule counts from 3%), pulse 0.178-0.181, first/last PSNR 0.7-1.4 dB under S. Sharp on crops
  (no blur), grainier. No small-first arm holds yet.
- Job 526 (hffe5) timings: B4 12.4-12.7 s, B5 15.0-15.1, B6 18.9, A1 18.86, A2 18.04, A3 21.5 (S 22.53). Measures
  in `post/TABLE.txt` once `post/done-hffe5` exists.
- Job 528 (hffm1, motion scene, text alone) ended 06:07 PST with 10 clips; warm device forwards there: small 0.71 s,
  full 2.24 s; its measures come with `post/done-hffm1`.

## In flight (blx04 broker; each chain = one 600 s preemptable job; 6 of 14 jobs used)
- chain hffe6 -> job 550: stream clip, hedgehog, seed 44: S, H32, C33, K32, C22, E31, E32, E22, E33, E42 (+ repeats).
- chain hffm2 -> job 551: motion scene: S, H32, C33, K32, C22, E31, E32, E22 (+ repeats).
- chain hffa1 -> job 552: start-picture clip, hedgehog: S, C31, C32, C42, H32, C33, E32, E22 (+ repeats).
  Wave-2 idea: the extra flicker comes from the hand-over at sigma 0.161 with 1-2 full forwards, or from the learned
  upscaler. H32/C33/C22 hand over at 0.297; K32 uses a bicubic upscale; E arms run the full forwards with Sol.
  At 06:18 PST they were 12th-14th in the line (about 2 h).
- detached `post1` (earlier run) finishes hffe5 and hffm1; detached `post2` (run 5196,
  `after1429.sh hffe6 hffm2 hffa1`) writes `/home/smarton/fasth3/data/t1429/post/done-<chain>`.

## Next step at the wake
1. `cd tt-project/t1429 && python steps1429.py table <labels>` or `tail -c 3000 post/TABLE.txt`; per-clip
   records `/home/smarton/fasth3/data/t1429/out/<label>/<name>.json` (`step_s`, `sections_s`, `noise_sha256`).
2. Thin-line measure (band c) on new clips: `/home/smarton/fasth3/private/sharp-chili/crisp.py` through
   `tt-project/harness/bin/fasth3-cpu`, detached; step-map sheets with `scratch/view1429.py`.
3. Look at crops (`post/crops/`) and diff videos (`post/clips/*-diff.mp4`) before any number is posted.
4. Post `ROWS fast-hyperflow arms (k/n)` (under 1,100 characters a part) and extend ROWS-arms.txt.
5. Seeds 42 and 43 for the 2-3 arms that hold (8 jobs left; at most 3 in the line), VBench through
   `fasth3-score --list` for arms that hold lines 1-5. A candidate goes to sulphur only with the motion scene
   beside the hedgehog. If nothing under 8.0 s holds, say so with the numbers and name the closest arm.
6. `ttp obligation progress o569` every 2 h (last about 06:14 PST); receipt when the ranking is complete.
