**task #1380: ErosMax start-picture clips, the model card's text-only prompt against the tree's request (picture also in the prompt)**

Hedgehog ex4 start picture, 10 s (243 frames), 1344x768, seeds 42, 43, 44, ErosMax v1t, the same start noise in every arm (proven per seed by the hash of every draw). blx04 broker jobs 127 and 129 (two passes 8 + 3 as served) and 158 (three more shapes). No change to the tree. The rule was written and hashed before the first clip (17:36 PST 12-05; first clip 18:15 PST); the head-drop and motion lines were added, dated, before their numbers were read.

**Answer**

1. **Blur: the text-only prompt does not fix it.** Head-window fur detail gains +0.12 / +0.18 / -0.02 at frames 8 / 24 / 120; the rule asked +0.3. Reading by the rule: MISSES (line 1 fails, lines 2 to 5 hold). The same on three more shapes: no +0.3 anywhere. The picture in the prompt is not why our ErosMax clips read softer than TT Console's.
2. **Repainted background and sign-text flicker: the text-only prompt fixes both on start-picture clips, at no cost in time.** On 8 + 3, background kept rises from 0.382 to 0.833 (TT Console 0.702), sign-text flicker falls from 1.71 to 0.37, fur flicker from 2.75 to 0.75. On 4 small + 3 full, background kept 0.816 against 0.348; the tree's request repaints the background on 3 of 3 seeds, text-only on none. On first+last-frame stream clips the two requests read the same (both pictures already hold the scene).
3. **Motion: holds.** VBench dynamic_degree is 0 for all 24 ErosMax clips (both arms, four shapes, three seeds), so the line (not lower by more than 0.10) holds, but at the score's floor: it cannot tell the arms apart (TT Console's clips score 1 / 0 / 0). The look (an AI's, stills only) finds the prompted action in both arms on every seed, and text-only is the arm that keeps the steady shot the prompt asks for.
4. **Matmul switches: all at full fidelity gain chest-fur detail by the rule (+0.25 / +0.10 / +0.59), but one seed carries it and the clip takes 23.98 s against 14.19 s.** Not worth serving as a whole.
5. **Head dip: text-only does not remove it** (0 / 13 / 13 px with the tree's request, 0 / 9 / 15 px text-only). Not a fix candidate for the head dip.
6. **What serving would change:** the key exists now, `MINIMAX_H3_PROMPT_KEYFRAMES=0` in the worker's environment, ltx-rt commit https://github.com/tenstorrent/tt-metal/commit/3170ed33b257 (task #1385, landed); unset keeps the tree's request. I recommend it for ErosMax start-picture requests. Sulphur has the rows of all four shapes, each with its motion row, and decides after its own A/B; task #1385 makes text-only the default in the tree.

**Head window, 8 + 3** (BOX=100,330,320,240, MARGIN=16; detail against the start picture's same window; raw export; frames 8 / 24 / 120)

| arm | seed 42 | seed 43 | seed 44 | mean | mean, sharpened | mean, as served |
|---|---|---|---|---|---|---|
| TT Console | 2.46 / 2.77 / 2.28 | 2.27 / 2.45 / 2.78 | 2.45 / 2.13 / 1.87 | 2.39 / 2.45 / 2.31 | | |
| tree request | 1.56 / 2.01 / 1.73 | 1.14 / 1.86 / 2.15 | 1.41 / 1.57 / 2.75 | 1.37 / 1.81 / 2.21 | 2.32 / 3.16 / 4.01 | 1.39 / 1.81 / 2.21 |
| text-only | 1.62 / 1.93 / 1.73 | 1.49 / 2.02 / 2.18 | 1.35 / 2.04 / 2.67 | 1.49 / 2.00 / 2.19 | 2.52 / 3.49 / 3.91 | 1.51 / 2.00 / 2.19 |
| text-only, full fidelity | 1.82 / 2.24 / 1.75 | 1.64 / 2.07 / 2.65 | 1.51 / 2.13 / 3.07 | 1.66 / 2.15 / 2.49 | 2.81 / 3.78 / 4.50 | 1.69 / 2.14 / 2.50 |

Frame 0 against the start picture (mean): TT Console 1.31, tree request 1.16, text-only 1.12, full fidelity 1.14. The blur rule's line is 2.09 / 2.15 / 2.01: text-only reaches it only at frame 120.

**Chest fur, 8 + 3** (BOX=270,520,120,90; three-seed mean; frames 0 / 8 / 24 / 120)

| arm | raw | sharpened | as served |
|---|---|---|---|
| TT Console | 1.25 / 1.91 / 2.64 / 1.60 | | |
| tree request | 1.01 / 1.24 / 1.03 / 1.74 | 1.88 / 1.94 / 1.67 / 3.25 | 1.25 / 1.28 / 1.05 / 1.77 |
| text-only | 1.04 / 1.17 / 1.06 / 1.88 | 1.86 / 1.89 / 1.72 / 3.53 | 1.25 / 1.25 / 1.04 / 1.89 |
| text-only, full fidelity | 1.06 / 1.42 / 1.15 / 2.47 | 1.87 / 2.26 / 1.87 / 4.74 | 1.25 / 1.46 / 1.15 / 2.49 |

Full fidelity less served switches, per seed at frames 8 / 24 / 120: seed 42 +0.37 +0.08 -0.06; seed 43 +0.13 -0.11 +0.21; seed 44 +0.24 +0.32 +1.61.

**Flicker, background, head drop, 8 + 3** (three-seed mean unless seeds are given; flicker is first.py on the x264 crf 17 export for every arm)

| arm | flicker: fur / sign text / leaves | background kept, seeds 42 / 43 / 44 (mean) | head drop px, seeds 42 / 43 / 44 | late frames like frame 0, at 120 / 239 |
|---|---|---|---|---|
| TT Console | 2.07 / 0.82 / 0.47 | 0.640 / 0.625 / 0.841 (0.702) | 9 / 6 / 6 | 0.687 / 0.585 |
| tree request | 2.75 / 1.71 / 2.37 | 0.179 / 0.143 / 0.825 (0.382) | 0 / 13 / 13 | 0.742 / 0.367 |
| text-only | 0.75 / 0.37 / 0.31 | 0.845 / 0.823 / 0.830 (0.833) | 0 / 9 / 15 | 0.875 / 0.835 |
| text-only, full fidelity | 0.77 / 0.35 / 0.25 | 0.845 / 0.819 / 0.830 (0.831) | 0 / 10 / 10 | 0.870 / 0.830 |
| dense one pass, tree request (task #1372's clips) | | 0.543 / 0.609 / 0.559 (0.570) | | |

- On the lossless frames the sign-text flicker reads 2.04 (tree request) against 0.92 (text-only), from task #1391's read of the same six clips: the same direction as on the export (1.71 against 0.37).
- Brightness: frame 0 fits the start picture the same in both arms (slope 0.869 and offset +10.5 with the tree's request, 0.868 and +10.8 text-only; TT Console 0.825 and +18.7). Frames 8, 24, 120 are within 0.7 levels in both.
- Same-noise pairs, text-only against tree request: PSNR 14.69 / 16.58 / 25.59 dB, PCC 0.497 / 0.655 / 0.956 on seeds 42 / 43 / 44. The clips differ a lot on seeds 42 and 43 because the tree's request repaints the background there. Full fidelity against served switches: PSNR 28.07 / 28.23 / 26.61 dB, PCC 0.976 / 0.977 / 0.966.
- An AI look at the 2x head crops and 4x chest crops beside TT Console's: TT Console shows fur strands at frames 8 and 24; all three of our arms are smoother there. Text-only shows no new fault. Full fidelity is slightly crisper.
- Head drop on the card's own CPU clip (task #1342's 22-frame clips, one seed): the card's clip does not duck, our device twins of it do. A weak reading that the dip is ours, not the model's.

**VBench, 8 + 3** (raw export, three-seed means)

| arm | subject | background | imaging | motion smoothness | dynamic degree (seeds 42 / 43 / 44) |
|---|---|---|---|---|---|
| TT Console (as delivered) | 0.9655 | 0.9789 | 0.7889 | | 0.33 (1 / 0 / 0) |
| tree request | 0.9704 | 0.9702 | 0.7849 | 0.9948 | 0.00 (0 / 0 / 0) |
| text-only | 0.9799 | 0.9881 | 0.7880 | 0.9959 | 0.00 (0 / 0 / 0) |
| text-only, full fidelity | 0.9811 | 0.9868 | 0.7893 | | |

Text-only is not worse than the tree request on any dimension.

**Three more shapes** (job 158; text-only against tree request, same noise, three-seed means; the first two are first+last-frame stream clips)

| row | stream, 3 small + 1 full Euler | stream as served, 4 Euler | start picture, 4 small + 3 full LCM |
|---|---|---|---|
| head detail, frames 8 / 24 / 120, text-only | 1.18 / 1.63 / 1.68 | 1.16 / 1.35 / 1.39 | 1.29 / 1.71 / 1.98 |
| head detail, tree request | 1.18 / 1.55 / 1.52 | 1.12 / 1.23 / 1.30 | 1.38 / 1.85 / 2.12 |
| chest fur, text-only less tree | -0.01 / -0.33 / +0.06 | +0.00 / -0.04 / +0.01 | -0.20 / -0.34 / +0.22 |
| flicker fur / sign text / leaves (x264 export) | 0.89 / 0.45 / 0.38 against 1.16 / 0.45 / 0.38 | 0.99 / 0.56 / 0.39 against 1.07 / 0.55 / 0.40 | 1.03 / 0.45 / 0.31 against 1.48 / 0.92 / 0.63 |
| background kept | 0.758 against 0.757 | 0.755 against 0.755 | 0.816 against 0.348 |
| head drop px, seeds 42 / 43 / 44 | 0 / 0 / 2 against 0 / 0 / 2 | 0 / 0 / 1 against 0 / 0 / 2 | 0 / 16 / 14 against 0 / 12 / 8 |
| last frame against the last picture | 29.63 against 29.77 dB | 29.19 against 29.25 dB | (no last picture) |
| dynamic degree, seeds 42 / 43 / 44 | 0 / 0 / 0 against 0 / 0 / 0 | 0 / 0 / 0 against 0 / 0 / 0 | 0 / 0 / 0 against 0 / 0 / 0 |
| seconds per clip | 6.63 against 6.92 | 9.56 against 9.84 | 11.57 against 11.87 |
| by the rule's line for these shapes | holds | holds | holds |

TT Console's row for these (its start-picture clips; it has no stream clip): head 2.39 / 2.45 / 2.31, flicker 2.07 / 0.82 / 0.47, background kept 0.702.

**Seconds per clip, 8 + 3** (my own jobs; the first clip of each arm left out; the host was loaded by other work, so this is not a speed reading)

| arm | clip | prompt | VAE encode | 8 small forwards | 3 full forwards | audio | decode | rest |
|---|---|---|---|---|---|---|---|---|
| tree request | 14.75 | 0.32 | 0.19 | 6.10 | 6.42 | 0.40 | 1.28 | 0.07 |
| text-only | 14.19 | 0.20 | 0.20 | 5.88 | 6.18 | 0.39 | 1.29 | 0.07 |
| text-only, full fidelity | 23.98 | 0.20 | 0.18 | 10.13 | 11.24 | 0.39 | 1.78 | 0.07 |

One steady forward: 0.72 s small and 1.86 to 1.93 s full with serving's switches, 1.18 s and 3.56 s at full fidelity. The parts add up to the clip within 0.03 s.

Stream clip against the 8.0 s target on the device: as served 9.84 s (tree request) and 9.56 s (text-only), 1.8 s and 1.6 s over; 3 small + 1 full 6.92 s and 6.63 s, under it. Cuts seen here: the text-only prompt, about 0.3 s a clip on every shape; the 3 + 1 split, about 2.9 s a clip, whose rows do not fall against the served shape (head 1.18 / 1.63 / 1.68 against 1.16 / 1.35 / 1.39). Which split goes on streams is the stream-speed task's call.

**The card's settings beside what ran:** the card's two-pass workflow (8 LCM forwards at about 0.46 megapixels, its learned latent upscaler, 3 LCM forwards at denoise 0.3, text-only prompt, the start picture as the guide at frame 0, dense attention) is what the text-only arms ran. The tree-request arm differs in one thing, the picture in the prompt. Not run: the workflow's video super resolution x1.3 and film grain after the decode, and its quantized files.

**What this rules out, and what is still open**
- Ruled out as the cause of the softness against TT Console, on four shapes: the picture in the prompt. The matmul switches are not the main cause either: at full fidelity frames 8 and 24 of the head window still read 1.66 and 2.15 against TT Console's 2.39 and 2.45.
- Still open for the softness in the first second: steps after the decode that TT Console's clips may carry, the model file, and the sampler's first steps.

**What happens next**
1. Task #1385 lands text-only as the default from these rows; sulphur runs its own A/B with the key.
2. Follow-ups in the hand-off: the same pair on scenes with real motion (here the motion score sat at its floor in both arms), and the matmul switches one at a time on chest fur with seconds per clip.

Files on blx04: `/home/smarton/fasth3/private/blur-textonly/ANSWER.txt`, `RULE-TEXTONLY.txt` with its hashes, `t10/TABLE.txt` (8 + 3, every row per seed), `st31/TABLE.txt`, `st4/TABLE.txt`, `ero4/TABLE.txt`, pairs `t10/pairs/tree-vs-text-s42.mp4` (also s43, s44; tree request left, text-only right), `t10/pairs/text-vs-textfull-s42.mp4` and `t10/pairs/st31`, `st4`, `ero4`.

This task's spend: about $60.
