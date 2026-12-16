# Task 1954 notes (ErosMax plain fast first + last, 10 s: the 0.5 s left to 8.0 s)

Run 7846 started 03:11 PST 2026-12-16. Nothing landed yet. No device job sent yet.

## Pass line (written before any A/B job, never rewritten)

A cut passes when it saves 0.05 s a clip or more on the clean clips, with picture and sound
byte-identical; or else the verdict and background lines hold. A missed line where my own
recommendation is to go ahead and the change is one small commit a revert undoes: go ahead and tell
the numbers (message id 3135).

## Split from job 241's logs (task 1951, rung 79872, seed 43, wall 8.643 s; box not clean)

Source: `/home/smarton/fasth3/data/t1951/out/t1/off/rows.jsonl`.
`step_end_s` counts from the denoising section's start, not the clip's start.

| part | s |
|---|---|
| text encode | 0.351 |
| picture encode | 0.279 |
| low-res set-up (packed sequence, low-res noise rows) | 0.06 |
| small stage preamble | 0.098 |
| small forwards 1 / 2 / 3 | 0.744 / 0.744 / 0.654 |
| learned upscale | 0.290 |
| after the upscale, before the refine line | 0.052 |
| full stage preamble | 0.094 |
| full forwards 1 / 2 | 2.033 / 1.918 |
| audio | 0.056 |
| decode (device-bound, dispatch 0.52 s, blend 0.01 s) | 1.201 |
| outside the stages | 0.053 |

Program cache misses 0 in every stage. AdaLN tables resident.

Pattern: a non-last LCM step costs about 0.09 s (small) / 0.115 s (full) more than the last step.
The last step skips the noise draw and the re-upload of latents and levels. It is not a
"first forward" cost.

## Code reads

- The refine noise is already drawn in a host thread beside the low-res stage
  (pipeline_minimax_h3.py 3521-3525). No cut there.
- CORRECTION (03:30 PST): the 4x8 denoise forward is eager, not a blocking trace (`trace_denoise` is
  quad-only, pipeline line 631; job 241's load row shows serving's ladder, which only applies untraced).
  `transformer(**inputs)` returns after host dispatch; `local_device_to_torch(velocity)` blocks until the
  device is done. So the host is free in between: cut A is a reorder, no thread needed.
- The middle 0-step `_denoise` returns at once (pipeline 5109-5110).
- Draw time on yyz2-c21u08's host (load 9.9, nice 19): `torch.randn` (32256, 128) 18.5 ms,
  (72576, 128) 42 ms (single-threaded), audio 0.1 ms. Cut A estimate: 2 x 18.5 + 42 = 0.079 s a clip.
- Other `lcm_step` callers: only tests/models/minimax_h3/test_scheduler_minimax_h3.py (lines 175-192,
  pass a generator as 4th argument): keep that signature working.
- LCM step on the host (pipeline 5540-5569): read both velocities, `lcm_step` in float32 (draws
  `torch.randn` on non-last steps, video then audio from one generator), pad, upload latents and levels.
- minimax_h3 has no stage timing tree: a profile needs host timers in the driver.

## Candidates

- A. Non-last LCM steps' noise drawn while the device computes (byte-identical). Estimate
  0.09-0.10 s a clip (2 small draws of about 4.1 M samples, 1 full of about 9.3 M). Draw rate to be measured.
- B. Rest of the non-last step's extra (pad, bf16, upload): only a device-side LCM step would cut
  it; not byte-identical. Likely no cut.
- C. Learned upscale 0.29 s: logs cannot split it (upload, device compute, readback).
- D. Stage set-ups (0.1 s x 2, 0.06 s, 0.052 s): logs cannot split them.
- E. Decode: device-bound; no host cut of 0.1 s on record.
- F. Encodes: compute for new inputs; reuse caches exist for repeats.

Stop condition not met: A is a host step off the recipe's needs, C and D need a profile.

## Plan

1. Job 1 on yyz2-c21u08: warm-up + profile with host timers wrapped in my driver (staged tree unchanged).
2. Cut A in the tree behind a default-on switch, CPU test for byte-identical output.
3. Job 2: A/B in one process, arms as blocks, seeds 42-44, 2 untimed + 3 timed clips an arm, quiet.
4. Land A alone if it passes. Limit: 4 device jobs, 40 box-minutes.

## State (03:32 PST, 4th compaction)

- Kit copied (sed 1951 -> 1954) to `tt-project/t1954/{send1954.sh,job1954.sh,drive1954.py}`, not yet adapted.
- No box folder, no ledger entry, no device job, no code change yet.

## Next step

1. Adapt the kit: modes prof (warm-up + host timers) and ab (blocks off/on/off/on), one process, no
   private lock, `fasth3_ab.py` beside the driver. Data folder `/home/smarton/fasth3/data/t1954/`.
2. Ledger entry, `/mnt/raid/smarton/fasth3-c21u08/t1954` (job.env, job/, jit cache copy of task 1951's),
   device-lint, `ttp occupancy`, send job 1 with `ttp detach`.
3. Code cut A: scheduler `lcm_noise(i, shape, dtype, generator)` + `lcm_step(..., noise=)`; pipeline draws
   both noises after `transformer(**inputs)` and before the first readback. CPU test: byte-identical.
4. Job 2 (A/B, quiet), ROWS note, land if it passes, final table.
