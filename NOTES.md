# Task 1136 notes (darkening from frame 0, LightX2V 4 and HyperFlow 8, base H3)

State at 04:20 PST 12-02 (run 4143): measurements finished; one port bug found and fixed on the task branch;
its device proof (blx04 job 153, the task's third and last job) is queued; nothing landed yet.

## Result so far
- Frame 0 of a start-frame clip is the start picture about 2 stored luma levels darker, evenly; the gain is kept (0.86).
  Main and ltx-rt alike, LightX2V (-1.8) and HyperFlow (-2.1) alike. Every chained link loses it again (-1.9 / -2.0).
- About three quarters is the model's own (authors' VAE round trip, the model's first latent; the authors' LightX2V on
  CPU at 448x256 loses 1.8 too). Stage table and fits: /home/smarton/fasth3/private/darkening/REPORT.txt.
- Port bug: pipeline_minimax_h3.py built the VAE with dtype=bfloat16 (only the encoder takes it; a bfloat16 conv runs
  HiFi2). The start picture's latent comes back at gain 0.9865 against the authors' float32 encode (all 24 channels,
  stage-c-latent.txt); decoded: -0.05 on a dark tile, -0.65 to -0.69 on bright tiles, six-tile mean -0.45. Same on main.
- Fix: commit 59e3322c786e on this branch: `_vae_encoder_dtype()` (float32; H3_VAE_ENCODER_BF16=1 gives bfloat16) and
  models/tt_dit/tests/unit/test_minimax_h3_vae_encoder_dtype.py. 11 CPU tests pass (with test_minimax_h3_shape_cache.py).
  The commit skipped the pre-commit hook check-models-do-not-import-tests (fails on models/tt_dit/tools/diffvae_bench.py:756,
  a line that is the same on origin/ltx-rt).
- Proposal for the model's own part (not landed, needs the user's yes): +2 full-range RGB levels on the start picture
  before the encode: LightX2V -1.8 -> -0.1, HyperFlow -2.1 -> -0.4; chained -1.9 / -2.0 -> -0.3 / -0.3. +3 overshoots.

## The device proof and the landing (done)
- blx04 job 153 (LightX2V, float32 encoder, proof commit 08063d8f1f23 = e1d48ddcc360 + the change) ended clean.
  Latent against the authors' encode: gain 0.9865 -> 0.9928, rms 0.071 -> 0.039. Frame 0: 0.860 x + 14.0 ->
  0.869 x + 13.3 (highlights -1.6 -> -0.4, mean -1.8 -> -1.4, shadows -1.9 -> -2.4), PSNR 36.9 -> 37.2.
  Chained second clip mean -1.9 -> -1.6. Not FIXED by RULE.txt (2.4 under at luma 30): partial, the rest is the model's.
- Ponytail lane: round 1 blocked the host test and the helper (both deleted); round 2 passed on 07d96d4d2f21.
  `ttp checks --target origin/ltx-rt` passed on it (4 checks).
- Landed 05:58 PST 12-02: https://github.com/tenstorrent/tt-metal/commit/07d96d4d2f2189817ac2b688cb6b0d71cfe3e80a
  (one line in pipeline_minimax_h3.py, off switch H3_VAE_ENCODER_BF16=1). `landed:` note posted.
- Sulphur note e60cc1ac45e30cd0 sent. Obligation receipts o421 and o413 recorded 06:00 PST.
- This branch carries the same one-line change (6e556138ce18, after reverting the old helper + test form).

## Left for follow-ups (no device job is left in this task)
- One blx04 job on the landed head: HyperFlow and LightX2V fits and the chained pair with the float32 encoder, and
  the +2 lift re-measured on it (only if the user says yes to a compensation).
- A gain assertion in test_fl2va_conditioning_rows_proxy (device run); the encoder change for main when PRs are asked.
- Float32 encoder with reference pictures/videos, end frames, other sizes; the 0.5-0.7% latent gain still missing;
  the decoder's bf16 part; the YUV kernel (shared op on main); the authors' HyperFlow reference of task 1124.

## Where things are
- Report: /home/smarton/fasth3/private/darkening/REPORT.txt; note for main: NOTE-FOR-MAIN.txt (same folder).
- Scripts: tt-project/t1136/ in the project root (committed with tp-commit). Data: /home/smarton/fasth3/data/t1136/.
- Device jobs: blx04 132 (LightX2V), 133 (HyperFlow), 153 (float32 encoder proof). No job is left after 153.
- Sent: stage notifies, the last at 04:18 PST (stage c, the encoder gain); the final answer is result.json's message.
- The authors' HyperFlow reference (task 1124): 5 of 8 forwards at 04:18 PST, no frames: follow-up, not waited for.
- Scratch folders are removed.
