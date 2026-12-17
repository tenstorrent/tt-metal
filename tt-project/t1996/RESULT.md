# Task 1996 result (blx04 jobs 177 and 226, AICLK 1350, 10 s 1344x768 ErosMax 8+3, seeds 42-44, steady clips; host load1 45-51)

| per clip (s, mean of 4 steady clips) | Euler 8+3 | LCM 8+3 (device step) | LCM minus Euler |
|---|---|---|---|
| wall | 13.62 | 13.74 | +0.12 (load 45 vs 51) |
| denoising section | 11.62 | 11.69 | +0.07 |
| steady small step | 0.656 | 0.665 | +0.009 (x8 = 0.07) |
| steady full step | 1.914 | 1.909 | -0.005 |
| first small step (from stage entry) | 0.777 | 0.787 | |
| first full step (from stage entry) | 2.008 | 2.025 | |
| host preamble small / full stage | 0.113 / 0.089 | 0.114 / 0.095 | |
| upscale | 0.333 | 0.310 | |
| small-stage end to full-stage entry | 0.387 | 0.372 | |

LCM step buckets (job 177, steady, seed 42): small 0.667 = forward call 0.136 + draw 0.010 + upload 0.074 + ops 0.001 + levels 0.002 + sync wait 0.444; full 1.92 = 0.300 + 0.021 + 0.17 + 0.001 + 1.43. Draw and upload run on the host while the device does the forward, so they do not add.
Same clip bytes between the two a1 arms (sha256 equal on seeds 42-44).

Findings
- LCM extra over a plain forward: 0.009 s a small step, none on a full step: about 0.07-0.08 s a clip, not 0.33 + 0.3 s. It is device-side (the step's elementwise ops), not host draw or upload.
- Set-up: no table write on a warm clip (99 rows resident). First step minus a steady step is the host preamble: 0.11 s (small stage) and 0.09 s (full stage). Of each preamble only 0.03 s is marked before the latent upload (static refiner 0.024, tables, index); the other 0.06-0.08 s is the video and audio row upload (pad plus bf16 write), device idle.
- 0.08 s residue named: the 0.37 s from the last small step to the full stage's entry is the learned upscale 0.31 plus 0.06 s of host work after it (scale_noise of the full-size rows in _denoise_refine); the rest is small: from job 226's LCM rows (mean of the 4 steady clips) the wall 13.739 s minus the five sections (encoder 0.405, vae_encode 0.323, denoising 11.690, audio 0.058, vae 1.228) leaves 0.035 s outside the sections; inside denoising 0.004 s lies before the first stage's entry mark and 0.015 s after the last step.
- All of this is serial host work with the device idle: about 0.25 s a clip (preambles 0.21 + 0.06 after the upscale, less the 0.03 static marked).

Open cuts, each at most: latent-row upload 0.13 s (both stages; overlap or a pre-converted bf16 copy), stage-two scale_noise 0.06 s, static refiner overlap 0.05 s, LCM device ops 0.07 s. Total at most about 0.3 s of the 5.7 s gap to 8.0 s (13.7 s now). The row upload (0.13 s) is over the 0.05 s bar and the others are not; task 2021 builds the host/device overlap (message id 6883); nothing landed.
