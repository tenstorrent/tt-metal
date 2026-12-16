# Task 1965: ErosMax plain fast first + last, 10 s: the LCM step on the device (behind a switch)

Run 7885 started 05:17 PST 2026-12-16. Fork: ltx-rt 7e0d7e11c5af.

## Pass line (written before any A/B job)
- Saving at least 0.1 s a clip (switch on against off, same job, same noise, seeds 42-44, steady clips), AND
- every same-noise pair passes the verdict line (VBench not worse than off, side-by-side look clean) and the
  background-stability line.
- Else: stop, turn nothing on, hand the numbers back as a proposal (the line stays open; only the owner closes it).

## Design
- Switch: `MINIMAX_H3_LCM_DEVICE_STEP=1` (off by default; off = today's bytes). Untraced LCM jobs only (a fresh
  noise tensor after a trace capture is not safe; the 4x8 denoise is eager).
- On: the latents stay on the device for the whole stage. Each step: `v *= sigma*(1-sn)`, `held *= 1-sn`,
  `held += v`, `held += bf16(sn*noise)`; the noise is drawn on the host from the same generator in the same order
  (video, then audio) and uploaded after the forward's dispatch, so draw + scale + upload run while the device
  computes the forward. No velocity read-back and no latent re-upload on non-last steps. The last step of a stage
  steps on the device too and the latents are read back once, as the Euler branch does (bf16 final latent).
- Scheduler helper `lcm_step_coefficients(i)`; CPU test against `lcm_step`.

## State (updated 05:52 PST, after the 5th compaction)

- Land head: d2770f22abba (code alone, 52 added lines, on a4828ebf596f). Notes and kit commits sit above it and stay off ltx-rt.
- CPU proof done by hand (`-k lcm` 6 passed on the head; the new test fails on a4828ebf596f's code). `ttp checks --tests` cannot route it.
- Ponytail: pass on d2770f22abba (`$TTP_RUN_DIR/ponytail.json`, run 7885), one note fixed (docstring).
- Job a1 (blx04 broker job 035, tree 56f56bf5e7b5, 05:37-05:42 PST, exit 0, 665 box seconds booked), 6 timed clips an arm, chip clock 1350 MHz, host load 42-50:
  - denoise section off 6.661 s, on 6.386 s: 0.275 s a clip saved (round 1 0.312, round 2 0.239); clip 8.622 -> 8.320 s.
  - reconcile: forwards 0.200 + set-up 0.087 = 0.287 in the parts the arm changes; residue encoder 0.044 (host noise), the rest under 0.02; sum 0.302.
  - ab-check: profile bucket 0.294 s a clip (uploads 0.182 + rest 0.112) against 0.275 s: `fasth3-reconcile bucket` exit 0.
  - gap: on arm 8.32 s against 8.0 s: about 0.3 s left.
- Pairs (round 1, off against on), sheet folder `/home/smarton/fasth3/private/lcm-device-step-1965/`:
  - s42 PCC 0.99421, export PSNR mean 31.34 dB, audio cosine 0.147; s43 0.99829, 35.42, 0.750; s44 0.99784, 33.42, 0.746.
  - worst frames of s42 and s44 looked at: same scene and background, no seams or artifacts, another motion path in the middle.
  - background (bgstab.py, mp4 reading): swim_mean 0.1578/0.1490/0.1673 -> 0.1579/0.1484/0.1578, ratio_own 1.022/1.085/0.939, line at 0.116: inside. Static cameras.
- Running detached (run 7885): `t1965-vb` (VBench, 3 fast dims, 6 clips; logs in the sheet folder's `vb/`), `t1965-a2` (job a2: the same A/B on tree-d2770f22abba, timeout 375 s; the chain retries while another job waits on blx04).
- Left: read `worst-s43-f126.jpg`, the arm's static_frac, the audio's own quality for both arms; VBench rows (on not worse than off); job a2's rows (`out/a2-1/rows.jsonl`, `on` rows carry "stepped on the device"); then land d2770f22abba alone with `ttp push` from a land branch, `ttp note "landed: ..."`, `bin/fasth3-gap-row beyond-list 0.275 <commit> 1965`; result.json with the follow-ups (default-on for this cell, the other LCM cells, what is left to 8.0 s, the harness owners row).
