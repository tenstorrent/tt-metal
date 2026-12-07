**Is the fast arm of the v1 low-step 10 s text cell as sharp and as free of shimmer and artifacts as full? Not fully.** Fresh pairs on today's ltx-rt, ready for your and Steve's look (task #1427).

Cell: h3-10eros-max (file v1t), 10 s text job, 1344x768, 4 forwards, ltx-rt https://github.com/tenstorrent/tt-metal/commit/74d30a3909cd, blx04 (jobs 487 and 488, rendered 02:49 and 02:55 PST 12-07), seeds 44 / 42 / 43, one start noise per seed.
- **D** dense, what serving sends for this cell today: 4 full-size forwards.
- **L** the held cell, the tree's default when serving sends no low-res key: the first 2 of 4 forwards at 2/3 size.
- **T** 3 small forwards, learned upscale, 1 full-size refine.

**Answer**
- **L** is as sharp as D in both scenes and 2.0-2.3 s faster, but it flickers more: 12-14% more flicker on still regions of the hedgehog clip, and in the moving scene its one-frame brightness jumps are about twice D's (6-8 against 3-4 grey levels).
- **T** is the fastest and the calmest on the hedgehog, but visibly softer than D in the moving scene in all 3 seeds (whole-frame detail 0.57-0.79 of D), and its audio is 4-5 LU quieter there.
- **Pick (a proposal only):** D for what users see now; of the two fast arms L, not T. The cell stays off users until your own word after Steve's look.
- Rule (written before the first clip, `/home/smarton/fasth3/tt-metal/tt-project/t1427/RULE.txt`): no warping, seam, band or garbled detail in L or T only, so no miss by the look; the background rule counts no pair (still camera on the hedgehog; no textured still background in the moving scene). The rule's VBench number (imaging quality, arm minus D) is not scored yet: if T's mean in the moving scene comes out at -0.010 or lower that is a miss of T, because the look already shows T softer there; L cannot miss on it, because the look does not show L softer in either scene.
- First pass, reported and not a drop: from the same noise the arms paint different pictures, so PSNR is 13.5-16.3 dB and PCC 0.36-0.73 in every pair.

**Pairs** (arm beside D, the x8 diff under the colour video; export: raw x264 veryfast crf 17 mbtree=0, no filter). R = `/home/smarton/fasth3/private/lowres-first2-v1t-10s-look/2026-12-07`
- `R/pairs/<motion|hedgehog>-<L|T>-s<44|42|43>.mp4`, each with `-diff.mp4` and `-stack.mp4` (36 files)
- 2x crops at frames 8, 24, 120: `R/crops/<motion|hedgehog>-s<seed>-crops.png`
- full tables: `R/table-mo.txt`, `R/table-hh.txt`

**Hedgehog** (the ex4 prompt as text, still camera)

| seed | arm | still flicker (grey levels/frame) | pulse | hair detail vs D at frames 8 / 24 / 120 | luma minus D | PSNR dB / PCC / audio cosine | background swim px/frame |
|---|---|---|---|---|---|---|---|
| 44 | D | 0.340 | 5.6 | | | | 0.036 |
| 44 | L | 0.381 | 5.5 | 1.26 / 1.12 / 1.39 | +4.1 / +4.1 / +3.4 | 16.3 / 0.73 / 0.53 | 0.038 |
| 44 | T | 0.331 | 3.9 | 1.16 / 1.31 / 1.47 | +1.9 / +1.2 / +1.5 | 16.3 / 0.71 / 0.44 | 0.034 |
| 42 | D | 0.335 | 5.4 | | | | 0.051 |
| 42 | L | 0.382 | 5.0 | 0.63 / 0.95 / 1.08 | +4.2 / +3.7 / +4.3 | 14.6 / 0.59 / 0.62 | 0.028 |
| 42 | T | 0.328 | 3.8 | 0.67 / 1.09 / 1.23 | +3.3 / +2.7 / +3.5 | 14.6 / 0.55 / 0.56 | 0.054 |
| 43 | D | 0.325 | 5.9 | | | | 0.035 |
| 43 | L | 0.368 | 5.2 | 1.52 / 1.20 / 1.18 | +4.1 / +4.7 / +4.9 | 15.9 / 0.68 / 0.39 | 0.022 |
| 43 | T | 0.309 | 4.0 | 1.44 / 1.00 / 1.41 | +2.5 / +2.3 / +2.4 | 16.1 / 0.67 / 0.32 | 0.039 |

Known artifacts in these 9 clips:
- Blur of fine texture: none in any arm; fur and spines are as sharp in L and T as in D at 2x (seed 42 frame 8 reads lower only because the pose differs).
- Shimmer on still regions: every clip, D too, shows the same fine dot grid of frame-to-frame change over the fur. L has 12-14% more still-region flicker than D, T 2-5% less.
- Flicker step at decode joins and pulse: every clip, D too, dips in brightness every 17 frames (frames 68 to 187): D -1.0 to -1.25 grey levels, L -0.9 to -1.25, T -0.5 to -0.9.
- Background repaint or drift: none; the background number is not counted by the rule (camera still).
- Darkening after the first frames: none; every arm stays within +0.1 to +2.5 grey levels of its own frame 0.
- Audio: -10.7 to -13.2 LUFS with peaks at 1.0 in every arm, D too.

**Motion** (the most-motion prompt of the 11-29 pairs, a tracking shot along shop fronts). Each arm paints a different street from the same noise, so the diff videos and the fixed-window crops compare different content; the whole-frame detail ratio is the sharpness row here.

| seed | arm | whole-frame detail vs D at frames 8 / 24 / 120 | mean brightness step, grey levels/frame (biggest) | pulse | PSNR dB / PCC / audio cosine |
|---|---|---|---|---|---|
| 44 | D | | 0.82 (3.1) | 1.7 | |
| 44 | L | 1.28 / 0.97 / 1.47 | 0.97 (5.8) | 2.0 | 15.2 / 0.50 / 0.79 |
| 44 | T | 0.71 / 0.57 / 0.64 | 0.81 (3.5) | 2.3 | 15.2 / 0.48 / 0.71 |
| 42 | D | | 0.94 (3.4) | 2.1 | |
| 42 | L | 1.00 / 1.20 / 1.36 | 1.12 (6.6) | 2.1 | 13.5 / 0.36 / 0.87 |
| 42 | T | 0.58 / 0.63 / 0.79 | 0.90 (4.5) | 2.0 | 14.4 / 0.41 / 0.83 |
| 43 | D | | 0.62 (2.5) | 1.2 | |
| 43 | L | 1.47 / 1.54 / 1.52 | 0.76 (3.4) | 1.3 | 14.6 / 0.37 / 0.86 |
| 43 | T | 0.78 / 0.75 / 0.64 | 0.64 (2.3) | 1.4 | 14.9 / 0.39 / 0.79 |

Known artifacts in these 9 clips:
- Blur of fine texture: T is softer than D in all 3 seeds (mannequin faces, leather, stone). L is not softer.
- Flicker step at decode joins: in seeds 44 and 42 every arm, D too, has one-frame brightness jumps on frames 52, 172, 196 and 220. L's are about twice D's (L seed 42, frame 219 to 220: the wall goes from 85.6 to 93.4); T's lie between.
- Shimmer on still regions: cannot be read, nothing is still under the moving camera.
- Background repaint or drift: none seen; the rule counts no pair (seed 42, T: swim 1.22 against D 0.59 px/frame on a mask of 2.5% of the frame, under the rule's 5%).
- Darkening after the first frames: none. In seed 43 L and T sit 2-5 grey levels under their own frame 0 while D rises; the content differs.
- In all three arms, D too: garbled shop-sign text. Seed 43: see-through mannequins behind the reflecting glass in the first second, in D and in L.
- Audio: T is 4-5 LU quieter than D; no clipping in any arm.

**Seconds per clip on the device** (warm: seeds 42 and 43, each arm's first clip left out; from the two jobs' own logs, no separate speed job)

| arm | motion | hedgehog | forwards (motion) | whole clip (motion) |
|---|---|---|---|---|
| D | 9.26 s | 9.20 s | 1.91 + 1.80 + 1.81 + 1.81 | forwards 7.32 + set-up 0.02 + decode 1.15 + audio 0.47 + text encoder 0.24 + residue 0.07 |
| L | 7.28 s | 6.88 s | 0.81 + 0.72 + 1.99 + 1.80 | 5.31 + 0.04 + 1.27 + 0.37 + 0.23 + residue 0.06 |
| T | 6.15 s | 6.29 s | 0.78 + 0.67 + 0.63 + 2.26 (the last holds the 0.30 s upscale) | 4.34 + 0.02 + 1.13 + 0.38 + 0.23 + residue 0.05 |

Residue is host time between stages that the log does not name. blx04's host load was about 155 (motion) and 90 (hedgehog) from other CPU work, which adds to the decode's host part.

**The model card's settings beside each arm** (https://huggingface.co/TenStrip/10Eros-Max)
- Card: "Samples LCM/simple, 8-12 steps with 10% VSA sparsity or 13% SLA sparsity on all blocks with start at 0.2."; it also lists "Euler/simple 4-8 steps"; "Using an upscale pass like in the workflows is still optimal but single pass is better than the beta7 version."; "First pass MP resolution around 0.4-0.6 will produce better quality."
- Card's workflow: pass 1 LCM, 8 steps at 896x512; learned latent upscaler; pass 2 LCM, 3 steps at denoise 0.3 at 1344x768; VSA 10%; super resolution x1.3 and film grain after decode.
- All three arms differ from the card in the same way: Euler in place of LCM, 4 forwards on a file the card runs at 8-12, dense attention (no VSA), no super resolution or film grain, serving's low-fidelity matmul switches.
- D: one pass, 4 Euler steps at full size (inside the card's "Euler/simple 4-8 steps"). L: not a card recipe. T: two passes like the card's workflow, but 3 + 1 where the card has 8 + 3; first pass at 896x512 (0.46 MP, inside the card's 0.4-0.6), the same learned upscaler, Euler refine from sigma 0.719 where the card has LCM at denoise 0.3.

**TT Console LightX2V**: no like-for-like clip exists (10 s text alone, same prompt). Nearest, NOT like for like (start picture, another model, Console's own encode, 22:06 PST 12-06): `/home/smarton/chat-run/cb/b4/ttc-s44.mp4`, `ttc-s42.mp4`, `ttc-s43.mp4`: still-region flicker 0.09 / 0.083 / 0.103 grey levels per frame, against 0.31-0.38 for our three arms on the hedgehog text clip.

**VBench** (subject consistency, background consistency, imaging quality, each arm against D): not scored yet, and the look does not wait for it. The 18 clips went to the scoring line at 03:35 PST; its copy to the exabox nodes failed at about 03:49 PST (rsync: broken pipe), so the line is scoring them on blx04 one at a time, about 3 minutes a clip: the rows are due at about 04:45 PST. They land in `R/vb/`, and `python3 /home/smarton/fasth3/tt-metal/tt-project/t1427/vbrows1427.py` prints the table with where the rule stands. A follow-up posts them.
