# Task 2057: arm-order check of the single-clip seconds of 12-16 (records only)

Written 12-17 00:10 PST. Nothing was measured: no device job, no render, no scoring.
Every number below is read from rows that tasks 2040, 2049, 2052 and 2055 wrote on 12-16
(`calc.py` and `forwards.py` beside this file recompute them). All rows keep their label:
single-clip, not clean.

## Answer

1. Kept encodes (the fault the review of task 2054 found): no figure told to chat changes by
   more than 0.05 s. The largest difference is 0.018 s (task 2040, 6 + 3).
2. One other arm-order effect shows up, in task 2049 only. Its pair job alternated the two arms
   clip by clip, and a clip that runs behind a clip of the other arm pays a set-up in its first
   forwards: dense +0.12 s, the small-first arm +0.28 s. With that taken out:
   - learned hand-off pair: 15.27 against 13.88 s, 1.39 s saved (told: 15.39 against 14.15 s, 1.23 s);
   - "learned arm 14.18 s" of the diagnostic job: about 13.8 s.
3. No verdict changes. Task 2049's arm missed on broken renders and on the background line and
   was closed with nothing landed; a larger saving does not reopen it.

## Table

Saving = base clip minus arm clip, means over the timed clips. "Corrected" takes out the
difference in text encode + picture encode between the two arms and, for task 2049, the
set-up after an arm switch.

| Task | Pair | Told to chat | Corrected | Difference | Changes a figure by more than 0.05 s | Changes a verdict |
|---|---|---|---|---|---|---|
| 2040 | first pass at 736x416 against 8 + 3 as served (j1) | 1.502 s (11.913 against 13.415) | 1.495 s | -0.007 | no | no |
| 2040 | small forwards 3-8 sparse (j1) | 0.568 s (12.847 against 13.415) | 0.564 s | -0.005 | no | no |
| 2040 | the card's whole Sol wiring (j2) | 1.857 s (11.580 against 13.437) | 1.853 s | -0.003 | no | no |
| 2040 | 7 + 3 (j3) | 0.616 s (12.830 against 13.446) | 0.603 s | -0.013 | no | no |
| 2040 | 6 + 3 (j3) | 1.309 s (12.137 against 13.446) | 1.291 s | -0.018 | no | no |
| 2040 | 8 + 2 (j3) | 1.884 s (11.562 against 13.446) | 1.882 s | -0.002 | no | no |
| 2049 | small first forward, learned hand-off, against dense (pair job, seeds 42-44) | 1.23 s (15.39 against 14.15) | 1.39 s (15.27 against 13.88): encodes +0.002, arm-switch set-up +0.158 | +0.16 | yes | no |
| 2049 | bicubic hand-off against dense (diagnostic job) | about 1.6 s (15.30 against 13.69-13.70) | 1.615 s (seed 42), 1.58 s (seed 44 against the seed-42 dense clip) | at most 0.02 | no | no |
| 2049 | learned arm clip of the diagnostic job | 14.18 s | about 13.8 s (13.79 and 13.84 for its two clips) | -0.35 to -0.40 | yes | no |
| 2052 | Flash pins on the voice form against as served (seeds 42, 43, 44, 52) | 0.48 s (15.99 against 15.51) | 0.475 s | -0.009 | no | no |
| 2055 | 8 + 3 as served | 13.66 s | 13.66 s | 0 | no | no |
| 2055 | fast 3 + 1 | 6.48 s | 6.48 s | 0 | no | no |
| 2055 | 3 + 2 as the tree runs it | 8.34 s | 8.34 s | 0 | no | no |
| 2055 | 3 + 2 with 3 + 1's colour step and refine sound | 8.29 s | 8.29 s | 0 | no | no |
| 2055 | picture encode 0.30 s for every recipe | 0.30 s | 0.29-0.31 s by recipe | 0 | no | no |

Figures that change (old, new):
- task 2049, learned hand-off pair: 1.23 s saved, new 1.39 s (dense 15.39, new 15.27; arm 14.15, new 13.88).
- task 2049, learned arm clip of the diagnostic job: 14.18 s, new about 13.8 s.
- nothing else.

## Per task: does the driver have the pattern, and what the rows show

- Task 2040: yes, the line is there (`drive2040.py:706`, kept encodes cleared only before
  untimed clips). It has no effect in this driver's order: each arm runs as one block behind an
  untimed clip of its own arm, and each timed clip has its own pictures, so every timed clip of
  every arm pays both encodes (text 0.33-0.37 s, picture 0.28-0.30 s). Encode sums by arm:
  j1 0.633 / 0.626 / 0.628, j2 0.643 / 0.640, j3 0.648 / 0.635 / 0.630 / 0.646 s.
  No set-up after an arm switch in a timed clip either (the untimed clip takes it).
- Task 2049: no such line; the driver never clears kept encodes. All clips use the same
  pictures and prompt, so after the untimed clips both arms reuse both encodes (text
  0.10-0.13 s, picture 0.004-0.005 s). Two position effects in its rows:
  - The pair job ran dense, arm, dense, arm per seed. Per-forward rows: a dense clip behind an
    arm clip has a first forward of 2.478 / 2.492 / 2.486 s against 2.368 and 2.360 s behind a
    dense clip (+0.121 s). An arm clip behind a dense clip has first two forwards of
    3.576 / 3.652 / 3.577 s (3.669 s in the diagnostic job) against 3.322 and 3.324 s behind an
    arm clip (+0.279 s). Seeds 42-44 of the pair job are all in the alternating position.
  - The first timed clip of each job pays about 0.38-0.40 s more text encode (0.480 and
    0.522 s against 0.10-0.13 s), whatever its arm. In the pair job that is the dense clip of
    seed 52, which is not in the 1.23 s that was told (seeds 42-44). In the diagnostic job it
    is the first learned-arm clip (14.184 s).
  - The seed-52 pair, where both clips ran behind a clip of their own arm, reads 1.690 s as
    written in RESULT.md and 1.31 s with that text encode taken out. So single clips put the
    saving at 1.3-1.4 s.
  - The bicubic clips and the dense clip of the diagnostic job each ran behind a clip with the
    same first stage: no switch set-up, encodes reused on both sides.
- Task 2052: no such line. One process per arm, two untimed clips first, the same pictures and
  prompt throughout: every timed clip of both arms reuses both encodes (text 0.105-0.147 s as
  served, 0.117-0.129 s with pins; picture 0.006 s). No arm switch inside a process.
- Task 2055: yes, the same kit as task 2040 (`drive2055.py:719`, `b10_2055.py:89`), with the
  same block order, so no effect: every timed clip pays both encodes (text 0.36-0.50 s, picture
  0.29-0.33 s in the single-clip job; 0.37-0.69 s and 0.28-0.34 s in the 10-at-once job). The 0.05 s between 3 + 2
  (8.34 s) and the extra arm (8.29 s) is scatter in the text encode under host load 73-162
  (outside the encodes: 7.640 against 7.641 s); no claim was told on it.
- For contrast, task 2054: its timed arms repeat one seed's pictures back to back, so only the
  first arm paid the picture encode (0.29 s against 0.04 s). That was told to chat at 23:09 PST.

## Reconcile (means over the timed clips; residue = whole clip minus the stage timers)

| Task, arm | text | picture | denoise | sound | decode | sum | whole clip | residue | inside denoise |
|---|---|---|---|---|---|---|---|---|---|
| 2040 j3, 8 + 3 as served | 0.360 | 0.288 | 11.523 | 0.056 | 1.193 | 13.420 | 13.446 | 0.026 | 0.09 set-up + 8 x 0.657 + 2.345 + 1.918 + 1.905 = 11.51; 0.013 unnamed |
| 2040 j3, 7 + 3 | 0.345 | 0.290 | 10.905 | 0.067 | 1.203 | 12.809 | 12.830 | 0.020 | 0.09 + 7 x 0.657 + 2.372 + 1.921 + 1.905 = 10.89; 0.015 |
| 2040 j3, 6 + 3 | 0.340 | 0.290 | 10.230 | 0.057 | 1.191 | 12.109 | 12.137 | 0.028 | 0.09 + 6 x 0.658 + 2.350 + 1.921 + 1.905 = 10.215; 0.015 |
| 2040 j3, 8 + 2 | 0.357 | 0.289 | 9.635 | 0.059 | 1.198 | 11.538 | 11.562 | 0.024 | 0.09 + 8 x 0.657 + 2.360 + 1.904 = 9.62; 0.014 |
| 2040 j1, 8 + 3 as served | 0.339 | 0.295 | 11.515 | 0.057 | 1.197 | 13.402 | 13.415 | 0.013 | last step ends at 11.501; 0.014 |
| 2040 j1, first pass 736x416 | 0.332 | 0.294 | 10.019 | 0.059 | 1.197 | 11.902 | 11.913 | 0.012 | 0.10 + 8 x 0.457 + 2.417 + 1.920 + 1.905 = 10.00; 0.017 |
| 2040 j1, small forwards 3-8 sparse | 0.335 | 0.293 | 10.944 | 0.058 | 1.194 | 12.824 | 12.847 | 0.023 | last step ends at 10.931; 0.014 |
| 2040 j2, 8 + 3 as served | 0.346 | 0.298 | 11.520 | 0.056 | 1.199 | 13.419 | 13.437 | 0.018 | last step ends at 11.506; 0.014 |
| 2040 j2, card's Sol wiring | 0.341 | 0.299 | 9.666 | 0.058 | 1.199 | 11.562 | 11.580 | 0.018 | last step ends at 9.651; 0.014 |
| 2049 pair, dense (seeds 42-44) | 0.100 | 0.004 | 13.792 | 0.057 | 1.415 | 15.368 | 15.386 | 0.017 | 6 forwards 2.485 + 5 x 2.257 = 13.771; 0.021 |
| 2049 pair, learned arm (seeds 42-44) | 0.101 | 0.004 | 12.551 | 0.059 | 1.405 | 14.120 | 14.154 | 0.035 | 0.713 + 2.889 + 4 x 2.233 = 12.534; 0.017 |
| 2049 diagnostic, dense (seed 42) | 0.126 | 0.004 | 13.659 | 0.057 | 1.432 | 15.278 | 15.300 | 0.022 | 2.360 + 5 x 2.257 = 13.644; 0.015 |
| 2049 diagnostic, bicubic (seed 42) | 0.133 | 0.005 | 12.022 | 0.061 | 1.436 | 13.657 | 13.693 | 0.036 | 0.562 + 2.434 + 4 x 2.253 = 12.009; 0.013 |
| 2052, as served (4 seeds) | 0.129 | 0.006 | 14.362 | 0.064 | 1.425 | 15.986 | 15.993 | 0.007 | seed 42: 6 steps end at 14.307 of 14.332; 0.025 |
| 2052, pins (4 seeds) | 0.120 | 0.006 | 13.893 | 0.058 | 1.418 | 15.495 | 15.510 | 0.014 | seed 42: 6 steps end at 13.907 of 13.932; 0.025 |
| 2055, 8 + 3 as served | 0.421 | 0.301 | 11.634 | 0.057 | 1.221 | 13.633 | 13.658 | 0.025 | 0.09 + 8 x 0.667 + 2.363 + 1.925 + 1.912 = 11.62; 0.014 |
| 2055, fast 3 + 1 | 0.400 | 0.301 | 4.477 | 0.057 | 1.221 | 6.456 | 6.484 | 0.028 | 0.08 + 3 x 0.657 + 2.403 = 4.456; 0.021 |
| 2055, 3 + 2 | 0.395 | 0.308 | 6.328 | 0.062 | 1.230 | 8.323 | 8.343 | 0.021 | 0.09 + 3 x 0.657 + 2.342 + 1.911 = 6.314; 0.014 |
| 2055, extra arm | 0.362 | 0.289 | 6.337 | 0.057 | 1.217 | 8.263 | 8.292 | 0.029 | 0.09 + 3 x 0.656 + 2.353 + 1.911 = 6.318; 0.019 |

The residue outside the stage timers is 0.007-0.036 s on every row, the same size on both
arms of each pair, so it moves no saving by more than 0.02 s.

Task 2052's 0.484 s saving by stage: denoise 0.469, text encode 0.009, sound 0.006,
decode 0.007, picture encode 0.000, residue -0.007.

## Gap to the 8.0 s target (user msg 3131). This task opens and closes no cut.

| Row | Clip time | Gap to 8.0 s |
|---|---|---|
| 2040, 8 + 3 as served (j1 / j2 / j3) | 13.415 / 13.437 / 13.446 s | 5.415 / 5.437 / 5.446 s over (as told) |
| 2040, first pass 736x416 | 11.913 s | 3.913 s over |
| 2040, small forwards 3-8 sparse | 12.847 s | 4.847 s over |
| 2040, card's Sol wiring | 11.580 s | 3.580 s over |
| 2040, 7 + 3 / 6 + 3 / 8 + 2 | 12.830 / 12.137 / 11.562 s | 4.830 / 4.137 / 3.562 s over |
| 2049, dense, corrected | 15.27 s (told 15.39) | 7.27 s over (told 7.39) |
| 2049, learned arm, corrected | 13.88 s (told 14.15) | 5.88 s over |
| 2049, dense / bicubic arm, diagnostic job | 15.30 / 13.69-13.70 s | 7.30 / about 5.7 s over (as told) |
| 2052, as served / pins | 15.99 / 15.51 s | 7.99 / 7.51 s over |
| 2055, 8 + 3 / fast 3 + 1 / 3 + 2 / extra arm | 13.66 / 6.48 / 8.34 / 8.29 s | 5.66 over / 1.52 under / 0.34 over / 0.29 over (as told) |

None of the arms of tasks 2040, 2049 and 2052 landed (each missed a quality line), so the
corrected rows open no cut.

## Batch line

Nothing was measured here, so there is no new batch. Every row keeps the label it was told
with: single-clip, not clean. Host load (1 minute) from the rows: task 2040 4.7-12.2
(20:01-21:15 PST 12-16); task 2049 pair job 17-22 (21:30-21:35 PST), diagnostic job 22-28
(22:27-22:31 PST); task 2052 as served 22-27, pins 27-46; task 2055 73-162 (22:39-22:42 PST).

## What records cannot answer

- Task 2052 has no per-forward rows in its results file, only step ends. Its arms never switch
  inside a process, so no switch set-up can sit in its timed clips.
- Task 2049's corrected saving rests on two reference clips per arm (seed 52 of the pair job
  and seed 42 of the diagnostic job) that agree within 0.01 s; the later forwards of single
  clips still scatter by about 0.1 s a clip, so 1.39 s is good to about 0.1 s.

## Sources

- Rows: `/home/smarton/fasth3/data/t2040/out/j{1,2,3}/rows.jsonl`,
  `/home/smarton/fasth3/data/t2049/out-{pair,diag}/<arm>/results.jsonl`,
  `/home/smarton/fasth3/data/t2052/out-pair/voice-{served,pins}/results.jsonl`,
  `/home/smarton/fasth3/data/t2055/out/j{1,2}/rows.jsonl`.
- Drivers: `tt-project/t2040/drive2040.py`, `tt-project/t2049/drive2049.py`,
  `tt-project/worktrees/t2052/tt-project/t2052/drive2052.py`, `tt-project/t2055/drive2055.py`.
- Told figures: `tt-project/state/worker-context/latest.md`, `tt-project/t2049/RESULT.md`,
  `TABLE-voice-2052.md`, `tt-project/t2055/TABLE.md`, the hand-offs of runs 8287 and 8312.
