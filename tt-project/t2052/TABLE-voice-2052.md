# Task 2052: Flash balanced pins at 79872 on the voice + picture form (10 s 1344x768, 6 forwards), pins vs as served, same noise
Seeds 42/43/44/52, job 305 on blx04, one job, both arms. Bars: tt-project/t2052/PASSLINE-2052.txt (written before any clip was opened).
Luma lines are read on raw clips; the serving host corrects them for users.

| line | bar | s42 | s43 | s44 | s52 | verdict |
|---|---|---|---|---|---|---|
| 1 clip seconds (served -> pins) | pins >= 0.3 s under | 15.97 -> 15.55 | 16.02 -> 15.47 | 16.05 -> 15.50 | 15.94 -> 15.52 | pass (mean 15.99 -> 15.51, 0.48 s; denoise 14.3-14.4 -> 13.9 s). Pins runs had host load1 27-46 against 22-27 for served. 10-at-once not run. |
| 2 still flicker pins/served | <= 1.10 | 1.02 | 0.97 | 0.88 | 0.97 | pass |
| 3 background stability ratio_mean | <= 1.10 each seed | 1.027 | 1.073 | **1.123** | 0.990 | **MISS on s44** (ratio_own 1.138); ends the task |
| 4 detail at frame 24 (pins/served; bar 90%) | luma within 2.0, detail >= 90% | 1.00 | 0.99 | **0.79** | 1.09 | miss on s44 only (luma diffs <= 0.6 on all seeds) |
| 5 last-frame PSNR pins - served (dB) | not > 1.0 under | +0.12 | +0.23 | -0.10 | -0.04 | pass |
| 6 VBench | | still scoring at hand-off | | | | not read |
| 7 sound rms pins - served (dB) | within 1.0 | -0.14 | -0.35 | -0.45 | -0.42 | pass; clipped share 2e-6 both |
| 8 voice likeness (ECAPA first-span) served / pins | >= 0.68 on as many seeds as served | 0.630 / 0.629 | 0.566 / 0.568 | 0.596 / 0.511 | 0.597 / 0.606 | neither arm reaches 0.68 on any seed; mean 0.597 / 0.578 |
| 8 words (wer_line served / pins) | pins not > 0.15 worse | 0.00 / 0.00 | 0.18 / 1.55 | 0.55 / 0.55 | 3.18 / 3.82 | miss on s43 and s52 (invented words differ by seed; the model babbles past the line on both arms) |
| 10 side-by-side look f8/60/120/180/240 | | looked at s44 grid: same scene, face, jacket, room; no visible difference at stills | | | | no visible difference at stills; the background miss is a measured warp ratio |

Conclusion: the pins save 0.48 s a clip (about 3 %), the gap to the 8.0 s target stays about 7.5 s. A background-stability miss on seed 44 (1.123 against 1.10) with a detail miss at frame 24 on the same seed, and word-count misses on two seeds, so nothing lands. The pics cell and the 10-at-once job were not run.
Pairs: voice-s<seed>-served-left-pins-right.mp4 in this folder (as served sound).
