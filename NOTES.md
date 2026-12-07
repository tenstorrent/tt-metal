# Task 1429 notes (fast HyperFlow for streaming)

State at 06:50 PST 2026-12-07 (run 5196). No code change on the task branch (notes and drivers only: `no_push`).
Drivers live in the project root, `tt-project/t1429/` (last commits on fasth3-opt: 7b1e481e79b9 wave-3 arms,
10f780ab536b wave-3 waiter, plan and post step; aca28ac6696d, 045a4f966953, faeb7b3ed9e8 plan lines).

## Done
- RULE: `/home/smarton/fasth3/private/fast-hyperflow/RULE.txt` (never edit).
- `ROWS fast-hyperflow S` sent 04:17 PST (`private/fast-hyperflow/ROWS-S.txt`).
- `ROWS fast-hyperflow arms (1/n)` sent about 06:14 PST: small-first arms on the stream clip, hedgehog, seed 44
  (job 517). Table file `/home/smarton/fasth3/private/fast-hyperflow/ROWS-arms.txt` (extend it, same path).
  S 22.57 s; C31 7.93 s but flicker x3.3-4.2, pulse 0.327 against 0.110; C32 10.19 s, C42 11.0-11.8 s, C62 12.87 s:
  flicker +14% to +30% (rule counts from 3%), pulse 0.178-0.181, first/last PSNR 0.7-1.4 dB under S. Sharp on crops
  (no blur), grainier. No small-first arm holds.
- `ROWS fast-hyperflow arms (2/n)` sent about 06:29 PST (job 526, hffe5; PART 2 of ROWS-arms.txt). It went out at
  1,109 characters, 9 over the limit of 1,100: say so in the hand-off; every later note is gated on `wc -m`.
  B6 18.9 s (17.6 s without one slow forward): sign -4%, leaves -8%, fur -6%, pulse 0.096: HOLDS every line.
  B5 15.1 s: +5% / +0.5% / +4%, pulse 0.116: small miss. B4 12.4 s: x4.1 / x3.5, pulse 0.286: miss.
  A1 (dddsssss) 18.9 s and A2 (ddssssss) 18.0 s: x2.4 / x2.3, pulse 0.162: miss. A3 (dddsssdd) 21.5 s (20.3 s
  without one slow forward): +1% / +10%: miss on leaves. Sol forward 1.82 s against 2.555 s dense.
  Thin lines (crisp.py band c) are held by every arm (1.69-1.77 / 1.15-1.19 against S 1.73 / 1.15).
- Reading: sharpness holds everywhere; steadiness is what is lost. A last step from 0.161 flickers 4x (B4, C31);
  Sol in the last two forwards 2.3-2.4x; the small stage + upscale add flicker of their own (C32 +19% / +14%
  against B5 +5% / +0.5% with the same end). Under 8.0 s only one full dense forward fits.
- Motion scene (job 528, hffm1, text alone, seed 44; a sideways tracking shot along shopfronts): warm seconds
  S 20.79, C31 6.96, C41 8.12, C32 9.01; first clips C42 10.12, C62 11.29. Small forward 0.705 s, full 2.245 s,
  hand-over forward 2.7-3.2 s. Each small-first arm paints a different scene from S (the small noise differs), so
  diff videos say nothing there; crops `post/crops/hffm1-t-s44-{centre,left,right,ground}.jpg`: C31 and C32 are
  softer and mottled in the first second (frames 8, 24), C41 and C42 close to S. Cadence 8-frame beat: S x1.02,
  C31 x1.09, C32 x1.10, C41 and C42 x1.12, C62 x1.02 (`post/cadence/hffm1-*.txt`).
- `ROWS fast-hyperflow arms (3/n)` sent 06:41 PST (1,082 characters; PART 3 of ROWS-arms.txt): the motion scene.
  Blink at the chunk join (frames 112-128, max/median step): S 1.13, C31 1.32, C32 1.32, C41 1.28, C42 1.29,
  C62 1.09. C41 first clip 7.72 s, warm repeat 8.12 s (hand-over forward 2.81 / 3.24 s). Line 3 and PSNR against S
  say nothing on this scene for small-first arms (they paint another scene; PSNR 13.3-14.4 dB). The arm set
  "arms" has its 3 parts: the next rows go out under a new arm-set name (e.g. `ROWS fast-hyperflow wave 2 (1/2)`).
- Obligation o569 progress recorded 06:42 PST (the 06:29 PST record's text says "06:37 PST": wrong stamp).

## In flight (blx04 broker; each chain = one 600 s preemptable job; 6 of 14 jobs used)
- chain hffe6 -> job 550: stream clip, hedgehog, seed 44: S, H32, C33, K32, C22, E31, E32, E22, E33, E42 (+ repeats).
- chain hffm2 -> job 551: motion scene: S, H32, C33, K32, C22, E31, E32, E22 (+ repeats).
- chain hffa1 -> job 552: start-picture clip, hedgehog: S, C31, C32, C42, H32, C33, E32, E22 (+ repeats).
- detached `post2` (run 5196, `after1429.sh hffe6 hffm2 hffa1`) writes
  `/home/smarton/fasth3/data/t1429/post/done-<chain>`.
- Wave 3 (the only untested route under 8.0 s: small forwards down to sigma 0.068, then ONE dense full-size
  forward 0.068 -> 0): arms C51 (5 small), F41 (4), F31 (3), K41 (F41, bicubic upscale). Detached waiters of run
  5196: `w3e` starts chain hffe7 (stream hedgehog) when `tt-project/t1429/hffe6.done` exists; `w3m` starts chain
  hffm3 (motion scene) when `hffm2.done` exists; plans are read at that moment from
  `tt-project/t1429/wave3.plan` (delete a line there to cancel that chain), max 1 job each. Detached `post3`
  runs `after1429.sh hffe7 hffm3` once post2 has ended. Risk to judge on crops: a refine from 0.068 is weak,
  so these arms may show the blur the user rejected. hffe7 also holds one C41 clip on the still scene (optional);
  hffm3 also holds B6 (+ warm repeat) and B5 on the motion scene (optional), which B6 needs before it can go to
  serving as a candidate.
- Seeds chain hffs1 (stream hedgehog, seeds 42 and 43: S, B6, B5; optional B6 warm repeat and the start-picture
  clip of S, B6, B5 at seed 44): detached `w3s` starts it when `hffa1.done` exists; detached `post4` runs
  `after1429.sh hffs1` once post3 has ended.
- Job count: 6 used + wave 3 (2) + seeds (1) + follow-ups of wave 2 (0-3) = 9-12 of 14; 2-5 left for seeds 42 and
  43 of any wave-2 or wave-3 arm that holds.
- Broker line at 06:43 PST: job 540 (another tenant, 25 min) running, 7 jobs ahead of 550. Expected: 550 starts
  about 07:50 PST, wave 2 read by about 08:40 PST, wave 3 and the seeds chain about 09:30-10:30 PST.

## Next step at the wake
1. `tail -c 3000 /home/smarton/fasth3/data/t1429/post/TABLE.txt` (sections per chain); per-clip records
   `/home/smarton/fasth3/data/t1429/out/<label>/<name>.json` (`step_s`, `sections_s`, `noise_sha256`).
2. Thin-line measure (band c) on new clips: `/home/smarton/fasth3/private/sharp-chili/crisp.py` through
   `tt-project/harness/bin/fasth3-cpu`, detached, only after the chain's `post/done-<chain>` exists (one CPU
   process a task); step-map sheets with `scratch/view1429.py`.
3. Look at crops (`post/crops/`) and diff videos (`post/clips/*-diff.mp4`) before any number is posted.
4. Post `ROWS fast-hyperflow arms (k/n)`: `test "$(wc -m < f)" -lt 1100 && ttp note "$(cat f)"`; extend
   ROWS-arms.txt.
5. Seeds 42 and 43 for the 2-3 arms that hold (B6 holds; B5 is the near miss), VBench through
   `fasth3-score --list` for arms that hold lines 1-5. A candidate goes to sulphur only with the motion scene
   beside the hedgehog (B6 and B5 have no motion clip yet: add them to a job). If nothing under 8.0 s holds,
   say so with the numbers and name the closest arm.
6. `ttp obligation progress o569` every 2 h (last 06:42 PST); receipt when the ranking is complete.
