# Task 1100: notes (run 3987, 2026-12-01; all times PST)

State: finished. Nothing is running, nothing is queued, no next step is left in this task.

## What was asked (the spec as replaced at 08:00)
- Part A, plain-upscale: task 1094's two-pass recipe with a plain bicubic or trilinear interpolation of the
  first-pass latent in place of the learned upscaler; one device job; words by a rule written first.
- Part B, records only: alley-three folder, stream-clip time estimates, recipe differences, the upscaler's size.
- The alley clip with a 640x480 first pass left this task at 08:00 (task 1101 renders it). AMENDMENT-640.txt,
  written for it here at 08:08 (before the 08:15 update reached this run), is not used by this task.

## What ran
- 08:18 rule: /home/smarton/fasth3/private/fine-noise/two-pass/AMENDMENT-plain-upscale.txt (never rewritten).
- 08:22 host interpolation: plain1100.py, record plain.jsonl (0.016-0.029 s each, 4 threads).
- 08:31-08:34 blx04 job 917 (600 s limit, preemptable, exit 0): four second passes, one model load. The only
  device job of this task. chain1100.sh exited 1 on its own marker line after the job had ended clean (a
  pipeline under `set -eo pipefail`; fixed with `|| true` afterwards); no retry was needed or made.
- 08:34-08:43 cpu1100.sh (through fasth3-cpu): export, shimmer, fur band, background, PSNR, stills, eight pairs.
- 08:44 sizerun1100.py: the learned upscaler's host time by part on 8 frames (upscaler-timing.json).
- 08:48 TABLE.txt section PLAIN UPSCALE (the 224 earlier lines unchanged), clips, pairs, index.html (index1100.py).

## Result
- bicubic: 'the learned upscaler is needed'. trilinear: 'the learned upscaler is needed'.
- Hedgehog seed 42 keeps the gain: 0.010 / 0.003 and 0.012 / 0.004 (whole frame / window) against the learned
  clip 0.011 / 0.008, the 8-dense anchor 0.023 / 0.023, dddd 0.028 / 0.025.
- Alley seed 6 loses it: 0.168 / 0.194 and 0.176 / 0.185 against learned 0.126 / 0.156, anchor 0.153 / 0.175,
  dddd 0.168 / 0.195.
- Not softer; the hedgehog's plain clips are harder and darker (detail 12.8 and 13.1 against 7.9). AI on stills.
- Second pass 8.07-8.29 s (unchanged device time); the interpolation 0.02-0.03 s against 509-525 s.
- Upscaler: 182 M weights, 530 G multiply-adds a frame-pass, 3.30 s a frame-pass on the host: 58 % blocks at
  48x84, 29 % blocks at 32x56, 12 % convs over frames.

## Where things are
- User-facing: /home/smarton/fasth3/private/fine-noise/two-pass/ (TABLE.txt, index.html, clips/, pairs/,
  AMENDMENT-plain-upscale.txt, UPSCALER-SIZE.txt, alley-three/).
- Data: /home/smarton/fasth3/data/t1100/ (exports/, measures/, out/ad0eadcc6592-v1tm025/); change ledger
  entry 6835 (its text still names the 640x480 clip that left the task).
- Here: drivers (blx04-submit.sh, run1100.sh, chain1100.sh, drive_t1100.py, cpu1100.sh, m1100.py, plain1100.py,
  size1100.py, sizerun1100.py, index1100.py, wf1100.py), records (plain.jsonl, upscaler-size.json,
  upscaler-timing.json, cases.json, spec-p2.txt, chain1100.state, chain1100.ran, cpu1100.status, cpu1100.log),
  the three notify texts. frames1100.py and /home/smarton/fasth3/data/t1100/frames/ were made for the
  640x480 clip and are unused.

## Not done, and why
- No VBench (not ordered: one clip a scene, read by the shimmer rule). No other seed, scene, size or recipe
  (the order: one job, then no further render). No 4-forward first pass or 2-forward second pass rendered
  (estimates only). No device port of the upscaler (proposed as the follow-up, with one block timed first).
- Notifies: the first spec's Part 1 (807 characters), hedgehog (804), alley (762), Part B (787); all queued
  until the run ends.
