# task #1205 notes (LightX2V first+last-frame job: uneven cadence / held frames)

Times PST. Output folder: /home/smarton/fasth3/private/lx-fl-pops/repro/ (RULE.txt, pops.py, holds.py, hostdec.py, read1205.sh,
REPORT-0030.txt, meas/, clips/, look/). Device data: /home/smarton/fasth3/data/t1205/out/<label>/ (blx04 ledger entry 7126).
Drivers (tracked, branch fasth3-opt): tt-project/t1205/{drive_t1205.py,run1205.sh,chain1205.sh,runm1205.sh,drive_main1205.py,blx04-submit.sh}.
Main's tree built by this task: tt-project/worktrees/t1205-main (ef845e9eb28a).

## State at 02:10 PST 12-03 (run 4439)
Verdict on the exact job (hedgehog ex4 first+last, seed 44, 243 frames, noise sha 66c38c4a09d805db): blx04 reproduces the chat's
fault, and tt-metal main and the served commit show the same on the same noise. So: no fix to land for this job; the answer is
a remedy proposal with a pair. Table: repro/TABLE.txt (made by `python -I table.py` from meas/*.txt and meas/*.holds.txt).

| arm | job | R lossless / export | held |
|---|---|---|---|
| ltx-rt head 51a4e808fa4c as served (lxh-e) | 366 | 0.29 / 0.18 | 12 |
| tt-metal main ef845e9eb28a (mlx-e) | 370 | 0.33 / 0.18 | 12, same frames |
| served commit 9cf21b09f31b (lxhs-e) | 379 | 0.34 / 0.20 | 12, same frames |
| 8 forwards (lxhv-f8-e) | 378 | 0.39 / 0.24 | 13, more static flicker |
| LCM sampler | 378 | 0.27 / 0.21 | 20 |
| video shift 3.0 / 9.0 | 378 | 0.40 / 0.28 and 0.35 / 0.21 | 29 / 11 |
| seed 45 | 378 | 0.31 / 0.21 | 16 |
| 5 s (124 frames) | 378 | 0.63 / 0.59 | 0: clean |
| CPU repair after decode, dejudder.py mid, on job 366's frames | none | 0.60 / 0.55 | 0 |

- The f202 clip's index is 2 ahead of ours (ffmpeg repeats its first frame twice): same pattern, lowest at render n mod 8 = 3, 7.
- The holds are in the DiT's latents on both trees (hostdec.py, latd.py), 10 s clips only.
- Start-frame-only clip (not the order's job), same noise 3cf73970d8b8d41b: main 10 holds, R 0.69 / 0.58 (job 370); head 20 holds,
  R 0.41 / 0.27 (job 366); served commit 21 holds, R 0.32 / 0.21 (job 379). Same places, shallower on main (look/*-a-s44.crops-8-23.png).
  Bisect arms: job 387 (lxb: head + MINIMAX_H3_AGMM_MODE=balanced) and job 388 (lxq: head + the four matmul settings serving sets for
  10Eros-Max V1: QKV hifi2, AGMM balanced, FF up lofi, SDPA lofi), each the a clip then the e clip.
- Lengths 8, 6, 9, 7 s on the exact pictures: job 386 (lxhl).
- Pair: repro/clips/pair4-lxh-e-s44-vs-mid.mp4 (as served left, repaired right, difference x8 under each).
- chainm and chainb ended 143: stopped by me by pid (their jobs were no longer needed); job 376 was cancelled by id before it ran.

## Device jobs (blx04 broker; 12 jobs / 120 box-minutes allowed)
366 (277 s), 370 (~600 s, exit 7 OutOfTime, clips kept), 373 (99 s, exit 6: my driver's guard), 378 (229 s), 379 (153 s),
386, 387, 388 queued at 02:10 behind another project's job 380. 376 never ran.
Readers (detached, run 4439): reads2 (386 and 387's clips), reads3 (388's); markers /home/smarton/fasth3/data/t1205/tmp/reads{2.l,2.b,3.q}.done.

## Next
1. When the markers exist: `python -I table.py` in the repro folder; look.py stills of lxb-a, lxq-a at 8-23 beside mlx-a's.
2. Finish repro/PROPOSAL.txt (PENDING lines), `ttp note --reply 66fba9e8d523c0ac` to sulphur, one `ttp notify`, then
   `touch /home/smarton/fasth3/private/urgent-2698-answered`. result.json with `no_push`.

## Reading a clip
fasth3-cpu bash /home/smarton/fasth3/data/t1205/tmp/read-one.sh IN.yuv NAME  -> clips/NAME.mp4, .diff.mp4, meas/NAME.txt, meas/NAME.holds.txt
