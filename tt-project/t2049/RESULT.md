# Task 2049 result: small first forward on HyperFlow-Flash (written 22:50 PST 2026-12-16)

Verdict: **MISS, lever closed, nothing landed.** Pass line: PASSLINE.md, commit 25c1208a0ca5, written before any clip.

Form of every row: HyperFlow-Flash, 6 forwards, voice + start picture anchored at the first frame, 10 s (243 frames),
1344x768, blx04 through its broker. The arm is our own (the model card describes no low-res pass): forward 1 at
736x416 (latent 26x46), forwards 2-6 at 1344x768, keys MINIMAX_H3_FLASH_LOWRES_JOB=1, MINIMAX_H3_LOWRES_STEPS=1,
MINIMAX_H3_LOWRES_SIZE=736x416. Baseline = the dense clip of the same seed from the same noise (off arm of this pair).
Code: branch ttp/t2049-flash-opt-in-small-first-forward-forward, key b1ae88c7d595, tests fe6eb6c56007, on task 2040's
size switch (b4aecc31cfea); not on ltx-rt.

## 1. Arm as specified (learned upscaler), pair job 302 (21:30-21:35 PST 12-16, seeds 52 / 42 / 43 / 44)
| line | s52 | s42 | s43 | s44 | verdict |
|---|---|---|---|---|---|
| background ratio arm / dense (bar 1.10) | 4.195 | 1.574 | 1.784 | 3.216 | MISS on every seed |
| frames broken against dense (of 243) | 51 | 209 | 27 | 162 | broken renders |
| PSNR against dense (dB) | 14.72 | 6.15 | 17.02 | 9.17 | |
| seconds single clip, dense / arm (not clean: load 17-24, arms alternated) | 15.618 / 13.928 | 15.395 / 14.053 | 15.393 / 14.294 | 15.369 / 14.116 | 1.23 s under dense on seeds 42-44 |

## 2. Cause, diagnostic job 310 (22:27-22:31 PST 12-16, seed 42; warm-up seed 41)
- The learned upscaler's output at the hand-off goes out of range on the one-forward estimate: input abs max about 10
  (median per latent frame 8.75), output median 30.09 and up to 185.62 at latent frame 8 (seed 41: up to 191.72 at
  frame 37). At the hand-off weight 1 - sigma = 0.0173 that is about 3.2 in a start whose noise has std 1.
- Stage 1 itself is sane on every clip. The arm is deterministic: its repeat after a dense clip is byte-equal (frames
  b035206936..., sound too), so no table is overwritten between clips and there is no memory fault.
- Dense seed 42 is byte-equal between jobs 302 and 310 (frames 5638d276b8...).
- The same upscaler at the same shape works on clean 8-forward latents (ErosMax, task 2040): the fault is its
  behaviour on a one-forward estimate. It is shared code, not this key's path, and nothing served feeds it one.

## 3. Arm with a bicubic hand-off (MINIMAX_H3_LOWRES_UPSCALE=bicubic), job 310, against dense from the same noise
Dense seed 44 is job 302's clip (noise and conditioning hashes equal; dense is byte-equal across the two jobs on seed 42).
luma lines are read on raw clips; the serving host corrects them for users
| line | s42 | s44 | verdict |
|---|---|---|---|
| frames broken against dense (of 243) | 0 | 0 | clean render |
| background stability (t990/bgstab.py, Y plane) ratio_mean / ratio_own (bar 1.10) | 0.721 / 0.766 | **1.257 / 1.243** | **MISS on s44** |
| swim px a frame dense / arm; camera px a frame dense / arm | 0.834 / 0.601; 0.226 / 0.218 | 0.292 / 0.367; 0.188 / 0.339 | |
| whole-frame flicker F, frames 24-242, arm / dense (quick read) | 0.856 | 1.074 | |
| detail (mean abs Laplacian of Y) frame 0, dense / arm (quick read) | 1.704 / 1.707 | 1.718 / 1.723 | no first-frame loss |
| detail frame 8 / 24 / 120, dense then arm | 2.28 2.54 3.11 / 2.41 2.84 3.54 | 2.11 2.48 2.75 / 2.18 2.67 3.08 | arm not below dense |
| mean luma frame 0 / 8 / 24 / 120, dense | 43.62 / 47.70 / 50.85 / 49.75 | 43.72 / 43.89 / 43.63 / 44.63 | |
| mean luma frame 0 / 8 / 24 / 120, arm | 43.52 / 45.97 / 47.29 / 46.17 | 43.55 / 43.76 / 43.81 / 40.35 | s44 at frame 120: 3.4 under the start picture, dense 0.9 over |
| PSNR against dense (dB) | 21.61 | 19.88 | another clip of the same scene (the layout moves) |
| seconds single clip, dense / arm (not clean: load 21-28) | 15.30 / 13.693 | 15.369 (job 302) / 13.702 | about 1.6 s under dense |
| denoise seconds dense / arm | 13.659 / 12.022 | 13.789 / 12.076 | |

Seed 44's background ratio is over the written 1.10 on both readings. A re-pair would render the same two clips for
seed 44 byte for byte, so it could not pass: none was sent, and bars 3 and 5-9, first + last and the 10-at-once timing
were not run (the stop rule). The pic2040 rows, the voice rows and VBench were not made for the bicubic clips.

Clip time against the target: dense 15.30-15.39 s single clip, target 8.0 s, gap 7.3-7.4 s. The bicubic arm would stand
at about 13.7 s (gap 5.7 s) but does not ship.

Pairs: /home/smarton/fasth3/private/flash-small-first/voice-s44-dense-left-bicubic-arm-middle-diff-x4-right.mp4 and
voice-s42-...mp4 (dense, arm, difference x4); bg-sb/ (masks and swim maps); s52/s42/s43/s44.mp4 and sheets (job 302).
Data: /home/smarton/fasth3/data/t2049 (out-pair, out-diag, read/diag.txt, read/bgstab-sb.jsonl, read/sb-quick.txt).
