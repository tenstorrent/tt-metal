luma lines are read on raw clips; the serving host corrects them for users

# ErosMax fast recipes against 8 + 3: speed against quality (task #2055)

Order: message id 7046 (the owner's agent, 21:59 PST 12-16). Target: 8.0 s or less on the device for the 10 s clip (message id 3131).
Measured 22:37-22:52 PST 12-16 on blx04 through its broker (jobs 313 and 315), tree = today's serve line
[0f426385c2fe](https://github.com/tenstorrent/tt-metal/commit/0f426385c2fe2381ed95a535656dd03b070dac67), chip clock 1350 at each job's start.
ErosMax v1t, the request of task #2040 (first + last pictures, home.png as both, the 10-word spoken line), 10 s, 1344x768,
seeds 42-44, the same noise per seed in every arm. Pass lines: `tt-project/t2055/PASS-LINES.md`, committed 22:11:14 PST 12-16
(commit 72637aba0cbb on fasth3-opt), before any clip was rendered. Nothing landed, nothing changed on serving.

**Which recipes hold every written line: none.** Fast 3 + 1 is the only one under 8.0 s (6.73 s a clip, 10 at once) and it
loses the most detail (about twice 3 + 2's at frames 0 and 8) and invents background lights; 3 + 2 misses about as
many lines (last-frame PSNR on all seeds and VBench background_consistency among them) and is 0.66 s over 8.0 s.

## The table

| recipe | s a clip, 10 at once: to end of device work / to finished video | single clip | against 8.0 s (10 at once) | written lines against 8 + 3 | the look (a model's read of stills and frame sheets) |
|---|---|---|---|---|---|
| 8 + 3 LCM (web default, the reference) | 14.03 / 14.10 | 13.66 | 6.03 s over | the reference | its own flaws: seed 44 a lamp pops on by the bear in frames 4-8 and the bear is repainted at frame 24; seed 43 two wall lamps that are not in the start picture |
| fast 3 + 1 Euler (the Fast checkbox, as served) | 6.73 / 6.80 | 6.48 | 1.27 s under | MISSED. Detail and hair against the start picture on all 3 seeds at frames 0, 8, 24 and 120 (detail 14 to 22 below a bar of 1.0 at frames 0 and 8); luma at frames 0 and 8 on all seeds, at frame 24 on seeds 43 and 44; last-frame luma all seeds; loudness +1.5 / +1.8 / +2.6 LU (bar 1); still-quarter flicker seed 44 (5.7x); background ratio seed 44 (1.286, limit 1.250); sound floor seed 43 (+2.0 dB, bar 1.96) and seed 44 (+4.8 dB); last-frame PSNR seed 43 (-0.76 dB, bar 0.5) | MISSED. Invents background lights and objects: clear on seed 42 (frames 24, 120) and seed 44 (a new light string from frame 42); fingers streaky and see-through in fast gestures: clear on seed 43 (frame 72), slight on seed 42; hands and sleeves smeared on seed 44 (frame 42, where 8 + 3 is at rest, so not like for like) |
| 3 + 2 Euler (as the tree runs it: first pass's sound, no colour step; not served) | 8.66 / 8.73 | 8.34 | 0.66 s over | MISSED. Detail and hair on all 3 seeds at frames 0, 8, 24 (hair: seeds 42, 43) and 120, about half of 3 + 1's loss at frames 0 and 8; luma at frames 0 and 8 on all seeds, at frame 24 on seeds 43 and 44; last-frame luma all seeds; last-frame PSNR -1.3 dB on all seeds (bar 0.5); VBench background_consistency 0.9711 (bar 0.9741); loudness seed 43 (+1.6 LU) and seed 44 (+3.4 LU); still-quarter flicker seed 44 (3.6x); sound floor seed 44 (+3.05 dB) | MISSED. Hands and sleeves smeared in fast gestures: clear on seed 44 (frame 42), slight on seeds 42 and 43; background comparable to 8 + 3's |
| 3 + 2 Euler with the colour step and the refine pass's sound (extra arm; not servable from request keys alone) | not timed | 8.29 | single clip 0.29 s over | MISSED. Detail and hair on all 3 seeds at frames 0, 8, 24, 120; luma at frame 0 all seeds, frame 8 seed 44; head shift in frames 1-8 on seeds 42 and 43 (+1.2 grey levels, bar 1.0); VBench background_consistency 0.9708 (bar 0.9741); background ratio seed 44 (1.256, limit 1.250); loudness all seeds (+1.7 to +2.0 LU); still-quarter flicker seed 44; sound floor seeds 43 (+3.0 dB) and 44 (+7.1 dB). Last-frame PSNR and last-frame luma pass (better than 8 + 3) | MISSED. Background repaint clear on seed 42; hands clear on seed 44 (frame 42), slight on seeds 42 and 43 |

Words of the spoken line understood: 10 of 10 on every seed in every arm, nothing invented (line holds everywhere).
First-pass numbers against 8 + 3 (PSNR 20.8-23.6 dB, PCC 0.86-0.92, audio cosine about 0) only say the fast clips are
different clips from the same noise; they count for nothing here.
VBench rows are from the scorer's device backend. The lines that passed within 0.002 of their bar there (background_consistency on fast 3 + 1, motion_smoothness on all three) were scored again on CPU and pass there too, motion_smoothness on 3 + 2 by 0.00001 (0.95 of the seed SD below 8 + 3, the bar being 1.0); see 'VBench on CPU' below.
The look was read by a model on stills, 2x crops and frame sheets, not by a person watching the clips; the pairs are in
`/home/smarton/fasth3/private/fast-recipes-table/` for that.

## Seconds: single clip with the stage split (job 313, mean of seeds 42-44)

| recipe | wall (seed SD) | text encoder | picture encode | denoise | sound decode | picture decode | stages' sum, residue to wall | small forwards (first, then steady) | full forwards (first incl. upscale and set-up, then steady) | forwards' sum, residue in denoise | export (host, outside the wall) | 1-minute host load, per seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 + 3 LCM | 13.66 (0.05) | 0.42 | 0.30 | 11.63 | 0.06 | 1.22 | 13.63, 0.02 | 0.76, then 0.67 | 2.36, then 1.92 (upscale 0.30) | 11.62, 0.01 | 0.30 | 138 / 121 / 107 |
| fast 3 + 1 | 6.48 (0.10) | 0.40 | 0.30 | 4.48 | 0.06 | 1.22 | 6.46, 0.03 | 0.74, then 0.66 | 2.40 (upscale 0.34) | 4.46, 0.02 | 0.30 | 95 / 97 / 96 |
| 3 + 2 | 8.34 (0.07) | 0.40 | 0.31 | 6.33 | 0.06 | 1.23 | 8.32, 0.02 | 0.75, then 0.66 | 2.34, then 1.91 (upscale 0.30) | 6.31, 0.01 | 0.35 | 93 / 90 / 87 |
| 3 + 2 + colour step + refine sound | 8.29 (0.05) | 0.36 | 0.29 | 6.34 | 0.06 | 1.22 | 8.26, 0.03 | 0.74, then 0.66 | 2.35, then 1.91 (upscale 0.32) | 6.32, 0.02 | 0.26 | 73 / 74 / 73 |

Reconcile: forwards x their seconds plus the other stages give the wall to within 0.05 s in every arm (the residues above:
a few hundredths of a second of sampler and call overhead). A small forward costs 0.66-0.67 s, a full forward 1.91-1.92 s;
the first full forward carries the learned upscale (0.30-0.34 s) and the stage's set-up. So 3 + 2 is 3 + 1 plus one full
forward (1.91 s), and 8 + 3 is 3 + 2 plus five small forwards (3.3 s) and one full forward (1.9 s).
Earlier records of 3 + 2 on a single clip, 8.32-8.45 s (task #1954, task #1962, task #1965), agree with 8.34 s here.
The host was loaded by other work during both jobs (load 60-140 on 64 threads); the seeds' SD stayed at 0.05-0.10 s.

## Seconds: 10 at once (job 315)

The arm's 10 requests (seeds 42-51) queued at once on one box, one worker calling the pipeline back to back, the video
file written on a host thread behind it. No server in the path: serving's own queue and upload are not in these numbers.

| recipe | 10 requests to end of device work | a clip | to the finished video | a clip | mean clip wall | between calls, a clip | against 8.0 s | 1-minute host load |
|---|---|---|---|---|---|---|---|---|
| 8 + 3 LCM | 140.33 s | 14.03 s | 141.02 s | 14.10 s | 13.80 s | 0.23 s | 6.03 s over | 120 |
| fast 3 + 1 | 67.25 s | 6.73 s | 67.99 s | 6.80 s | 6.51 s | 0.21 s | 1.27 s under | 63 |
| 3 + 2 (as the tree runs it) | 86.60 s | 8.66 s | 87.28 s | 8.73 s | 8.44 s | 0.22 s | 0.66 s over | 68 |

"Between calls" is the time the driver spends between two pipeline calls, 0.21-0.23 s a clip, not split further; a
serving worker has its own figure for that. Every clip of each batch was complete (242 frames, no error row).

## Gap to 8.0 s and the open cuts

- Fast 3 + 1: 6.73 s a clip, 1.27 s under 8.0 s. No cut needed. Its room is worth one small forward more (4 + 1, about
  7.4 s) and nearly two (5 + 1, about 8.05 s): estimates from the per-forward seconds above, not measured, quality unknown.
- 3 + 2: 8.66 s a clip, 0.66 s over. Open cuts that keep the picture (all estimates from task #2053's sizing, none
  measured on this recipe): decoder matmul fidelity off 0.10 s; the next stage's set-up done ahead up to 0.18 s; to_qkv
  at low fidelity about 0.09 s (0.18 s on 8 + 3, scaled to 3 + 2's forwards). Together about 0.37 s: 3 + 2 would stand
  at about 8.3 s, a gap of about 0.3 s left. Closing that needs a lever that changes the picture (step cache on the full
  pass, 0-0.5 s, estimate; a smaller second pass with a x1.3 pixel upscale, sized at 2.5-3 s on 8 + 3, needs a build) or
  the chip clock, which is not ours. On a single clip 3 + 2 is 0.34 s over.
- 8 + 3: 14.03 s a clip, 6.03 s over; task #2053 found no route to 8.0 s for it.

## Missed lines, with their size per seed

Counting (message id 6722, as written in PASS-LINES.md): a line misses on a seed when over its bar there; a recipe holds
when no line misses on more than one seed and no miss is at 1.5 times its bar or more; background outside its limits on
any seed, or a look miss on any seed, is a miss whatever the other lines say. "lap" is fine detail (Laplacian energy)
against the start picture, "hair share" the hair-scale part of it, "luma distance" the absolute brightness difference to the
picture in grey levels; f0, f8, f24, f120 are frame numbers. Differences are arm minus 8 + 3 from the same noise.

### fast 3 + 1: missed lines (from `judge-fast31a.txt`, the near VBench lines from `judge-fast31a-cpu.txt`)

| line | 8 + 3, seeds 42 / 43 / 44 | fast 3 + 1 | difference | bar | misses, times the bar |
|---|---|---|---|---|---|
| background ratio (arm's swim over 8 + 3's) | swim 0.1587 / 0.1208 / 0.1110 | ratio 0.991 / 0.882 / 1.286 | | band 0.613-1.250 | s44 1.286 over 1.250 (1.03x the limit) |
| flick1923 still quarter | 0.204 / 0.186 / 0.190 | 0.199 / 0.192 / 0.243 | -0.005 / +0.006 / +0.054 | 0.009 | s44 5.73x its bar |
| lap f0 | 76.2 / 74.2 / 74.9 | 61.9 / 57.2 / 61.0 | -14.3 / -17.0 / -13.9 | 1.0 | s42 14.09x its bar, s43 16.75x its bar, s44 13.70x its bar |
| hair share f0 | 1.009 / 0.995 / 1.001 | 0.864 / 0.825 / 0.856 | -0.145 / -0.170 / -0.145 | 0.007 | s42 20.64x its bar, s43 24.20x its bar, s44 20.64x its bar |
| luma distance to the start picture f0 | 5.03 / 5.02 / 4.95 | 6.52 / 6.35 / 6.45 | +1.49 / +1.33 / +1.50 | 0.04 | s42 34.18x its bar, s43 30.51x its bar, s44 34.41x its bar |
| lap f8 | 85.9 / 84.1 / 84.1 | 67.8 / 61.6 / 67.0 | -18.1 / -22.5 / -17.1 | 1.0 | s42 17.42x its bar, s43 21.65x its bar, s44 16.45x its bar |
| hair share f8 | 1.093 / 1.084 / 1.075 | 0.914 / 0.861 / 0.913 | -0.179 / -0.223 / -0.162 | 0.009 | s42 19.89x its bar, s43 24.78x its bar, s44 18.00x its bar |
| luma distance to the start picture f8 | 4.38 / 4.46 / 3.98 | 4.90 / 4.79 / 5.23 | +0.52 / +0.33 / +1.25 | 0.26 | s42 2.02x its bar, s43 1.28x its bar, s44 4.86x its bar |
| lap f24 | 88.7 / 91.1 / 86.2 | 52.4 / 60.4 / 64.3 | -36.3 / -30.7 / -21.9 | 2.5 | s42 14.82x its bar, s43 12.53x its bar, s44 8.94x its bar |
| hair share f24 | 1.100 / 1.123 / 1.018 | 0.737 / 0.831 / 0.881 | -0.363 / -0.292 / -0.137 | 0.055 | s42 6.58x its bar, s43 5.29x its bar, s44 2.48x its bar |
| luma distance to the start picture f24 | 0.26 / 0.67 / 3.51 | 0.27 / 2.52 / 5.82 | +0.01 / +1.85 / +2.31 | 1.77 | s43 1.05x its bar, s44 1.31x its bar |
| lap f120 | 61.4 / 67.6 / 56.4 | 47.3 / 48.5 / 42.4 | -14.1 / -19.1 / -14.0 | 5.6 | s42 2.51x its bar, s43 3.40x its bar, s44 2.50x its bar |
| hair share f120 | 0.742 / 0.815 / 0.656 | 0.597 / 0.601 / 0.507 | -0.145 / -0.214 / -0.149 | 0.080 | s42 1.82x its bar, s43 2.69x its bar, s44 1.87x its bar |
| luma distance to the last picture, last frame | 4.23 / 4.25 / 4.21 | 4.58 / 4.83 / 4.28 | +0.35 / +0.58 / +0.07 | 0.02 | s42 17.50x its bar, s43 29.00x its bar, s44 3.50x its bar |
| last frame PSNR | 32.65 / 32.66 / 32.71 | 32.18 / 31.90 / 32.45 | -0.47 / -0.76 / -0.26 | 0.50 (0.5 dB) | s43 1.52x its bar |
| loudness LUFS | -17.32 / -16.96 / -18.13 | -15.81 / -15.18 / -15.56 | +1.51 / +1.78 / +2.57 | 1.00 (1 LU) | s42 1.51x its bar, s43 1.78x its bar, s44 2.57x its bar |
| sound floor dBFS | -67.14 / -68.17 / -70.93 | -67.08 / -66.17 / -66.16 | +0.06 / +2.00 / +4.77 | 1.96 dB (8 + 3's seed SD), never 3 dB or more | s43 1.02x its bar, s44 2.43x its bar (3 dB or more) |

Lines that pass: VBench subject_consistency, VBench background_consistency (near its bar on the device backend and on CPU; passes on CPU), VBench motion_smoothness (near its bar on the device backend and on CPU; passes on CPU), VBench dynamic_degree, flicker h3 (own mask), luma distance to the start picture f120, head shift f1-8, clipping share.

- first pass: PSNR 22.12 / 20.76 / 23.35 (worst frame 84 / 72 / 42) | PCC 0.9051 / 0.8660 / 0.9186 | audio cosine -0.00 / 0.02 / -0.01 (first pass only: these never count as a drop)

### 3 + 2 (as the tree runs it): missed lines (from `judge-fast32a.txt`, the near VBench lines from `judge-fast32a-cpu.txt`)

| line | 8 + 3, seeds 42 / 43 / 44 | 3 + 2 (as the tree runs it) | difference | bar | misses, times the bar |
|---|---|---|---|---|---|
| VBench background_consistency, mean of the 3 seeds [device] | 0.9761 (seed SD 0.0019) | 0.9711 | -0.0050 | arm mean not under 0.9741 | the seeds' mean 2.60x the seed SD |
| flick1923 still quarter | 0.204 / 0.186 / 0.190 | 0.175 / 0.178 / 0.223 | -0.029 / -0.009 / +0.034 | 0.009 | s44 3.58x its bar |
| lap f0 | 76.2 / 74.2 / 74.9 | 69.7 / 65.3 / 66.9 | -6.5 / -8.9 / -8.0 | 1.0 | s42 6.40x its bar, s43 8.77x its bar, s44 7.88x its bar |
| hair share f0 | 1.009 / 0.995 / 1.001 | 0.937 / 0.905 / 0.922 | -0.072 / -0.090 / -0.079 | 0.007 | s42 10.25x its bar, s43 12.81x its bar, s44 11.25x its bar |
| luma distance to the start picture f0 | 5.03 / 5.02 / 4.95 | 6.35 / 6.01 / 6.08 | +1.32 / +0.99 / +1.13 | 0.04 | s42 30.28x its bar, s43 22.71x its bar, s44 25.92x its bar |
| lap f8 | 85.9 / 84.1 / 84.1 | 77.3 / 71.2 / 74.4 | -8.6 / -12.9 / -9.7 | 1.0 | s42 8.28x its bar, s43 12.41x its bar, s44 9.33x its bar |
| hair share f8 | 1.093 / 1.084 / 1.075 | 1.001 / 0.956 / 0.994 | -0.092 / -0.128 / -0.081 | 0.009 | s42 10.22x its bar, s43 14.22x its bar, s44 9.00x its bar |
| luma distance to the start picture f8 | 4.38 / 4.46 / 3.98 | 5.47 / 5.28 / 5.51 | +1.09 / +0.82 / +1.53 | 0.26 | s42 4.24x its bar, s43 3.19x its bar, s44 5.95x its bar |
| lap f24 | 88.7 / 91.1 / 86.2 | 59.2 / 71.0 / 72.6 | -29.5 / -20.1 / -13.6 | 2.5 | s42 12.04x its bar, s43 8.20x its bar, s44 5.55x its bar |
| hair share f24 | 1.100 / 1.123 / 1.018 | 0.815 / 0.939 / 0.973 | -0.285 / -0.184 / -0.045 | 0.055 | s42 5.16x its bar, s43 3.33x its bar |
| luma distance to the start picture f24 | 0.26 / 0.67 / 3.51 | 0.75 / 3.24 / 5.78 | +0.49 / +2.57 / +2.27 | 1.77 | s43 1.45x its bar, s44 1.28x its bar |
| lap f120 | 61.4 / 67.6 / 56.4 | 51.3 / 54.2 / 48.0 | -10.1 / -13.4 / -8.4 | 5.6 | s42 1.80x its bar, s43 2.39x its bar, s44 1.50x its bar |
| hair share f120 | 0.742 / 0.815 / 0.656 | 0.650 / 0.667 / 0.570 | -0.092 / -0.148 / -0.086 | 0.080 | s42 1.16x its bar, s43 1.86x its bar, s44 1.08x its bar |
| luma distance to the last picture, last frame | 4.23 / 4.25 / 4.21 | 5.48 / 5.46 / 5.37 | +1.25 / +1.21 / +1.16 | 0.02 | s42 62.50x its bar, s43 60.50x its bar, s44 58.00x its bar |
| last frame PSNR | 32.65 / 32.66 / 32.71 | 31.36 / 31.34 / 31.46 | -1.29 / -1.32 / -1.25 | 0.50 (0.5 dB) | s42 2.58x its bar, s43 2.64x its bar, s44 2.50x its bar |
| loudness LUFS | -17.32 / -16.96 / -18.13 | -16.51 / -15.39 / -14.71 | +0.81 / +1.57 / +3.42 | 1.00 (1 LU) | s43 1.57x its bar, s44 3.42x its bar |
| sound floor dBFS | -67.14 / -68.17 / -70.93 | -66.82 / -66.62 / -67.88 | +0.32 / +1.55 / +3.05 | 1.96 dB (8 + 3's seed SD), never 3 dB or more | s44 1.56x its bar (3 dB or more) |

Lines that pass: VBench subject_consistency, VBench motion_smoothness (near its bar on the device backend and on CPU; passes on CPU), VBench dynamic_degree, background ratio (arm's swim over 8 + 3's), flicker h3 (own mask), luma distance to the start picture f120, head shift f1-8, clipping share.

- first pass: PSNR 22.01 / 20.79 / 23.41 (worst frame 84 / 66 / 42) | PCC 0.9033 / 0.8646 / 0.9177 | audio cosine -0.00 / -0.00 / -0.02 (first pass only: these never count as a drop)

### 3 + 2 + colour step + refine sound: missed lines (from `judge-fast32r.txt`, the near VBench lines from `judge-fast32r-cpu.txt`)

| line | 8 + 3, seeds 42 / 43 / 44 | 3 + 2 + colour step + refine sound | difference | bar | misses, times the bar |
|---|---|---|---|---|---|
| VBench background_consistency, mean of the 3 seeds [device] | 0.9761 (seed SD 0.0019) | 0.9708 | -0.0053 | arm mean not under 0.9741 | the seeds' mean 2.75x the seed SD |
| background ratio (arm's swim over 8 + 3's) | swim 0.1587 / 0.1208 / 0.1110 | ratio 0.866 / 0.803 / 1.256 | | band 0.613-1.250 | s44 1.256 over 1.250 (1.00x the limit) |
| flick1923 still quarter | 0.204 / 0.186 / 0.190 | 0.169 / 0.172 / 0.221 | -0.035 / -0.014 / +0.031 | 0.009 | s44 3.32x its bar |
| lap f0 | 76.2 / 74.2 / 74.9 | 68.5 / 64.6 / 66.8 | -7.7 / -9.6 / -8.1 | 1.0 | s42 7.59x its bar, s43 9.46x its bar, s44 7.98x its bar |
| hair share f0 | 1.009 / 0.995 / 1.001 | 0.925 / 0.896 / 0.912 | -0.084 / -0.099 / -0.089 | 0.007 | s42 11.96x its bar, s43 14.09x its bar, s44 12.67x its bar |
| luma distance to the start picture f0 | 5.03 / 5.02 / 4.95 | 5.77 / 5.34 / 5.55 | +0.74 / +0.32 / +0.60 | 0.04 | s42 16.98x its bar, s43 7.34x its bar, s44 13.76x its bar |
| lap f8 | 85.9 / 84.1 / 84.1 | 73.6 / 68.3 / 71.3 | -12.3 / -15.8 / -12.8 | 1.0 | s42 11.84x its bar, s43 15.20x its bar, s44 12.32x its bar |
| hair share f8 | 1.093 / 1.084 / 1.075 | 0.961 / 0.919 / 0.952 | -0.132 / -0.165 / -0.123 | 0.009 | s42 14.67x its bar, s43 18.33x its bar, s44 13.67x its bar |
| luma distance to the start picture f8 | 4.38 / 4.46 / 3.98 | 3.96 / 3.55 / 4.27 | -0.42 / -0.91 / +0.29 | 0.26 | s44 1.12x its bar |
| lap f24 | 88.7 / 91.1 / 86.2 | 55.9 / 66.7 / 67.6 | -32.8 / -24.4 / -18.6 | 2.5 | s42 13.39x its bar, s43 9.96x its bar, s44 7.59x its bar |
| hair share f24 | 1.100 / 1.123 / 1.018 | 0.775 / 0.892 / 0.915 | -0.325 / -0.231 / -0.103 | 0.055 | s42 5.89x its bar, s43 4.19x its bar, s44 1.87x its bar |
| lap f120 | 61.4 / 67.6 / 56.4 | 48.6 / 51.1 / 45.2 | -12.8 / -16.5 / -11.2 | 5.6 | s42 2.28x its bar, s43 2.94x its bar, s44 2.00x its bar |
| hair share f120 | 0.742 / 0.815 / 0.656 | 0.619 / 0.628 / 0.535 | -0.123 / -0.187 / -0.121 | 0.080 | s42 1.55x its bar, s43 2.35x its bar, s44 1.52x its bar |
| head shift f1-8 | 0.64 / 0.62 / 0.97 | 1.80 / 1.79 / 1.27 | +1.16 / +1.17 / +0.31 | 1.00 (1.0 grey level) | s42 1.16x its bar, s43 1.17x its bar |
| loudness LUFS | -17.32 / -16.96 / -18.13 | -15.29 / -15.27 / -16.38 | +2.03 / +1.69 / +1.75 | 1.00 (1 LU) | s42 2.03x its bar, s43 1.69x its bar, s44 1.75x its bar |
| sound floor dBFS | -67.14 / -68.17 / -70.93 | -66.56 / -65.16 / -63.87 | +0.58 / +3.01 / +7.06 | 1.96 dB (8 + 3's seed SD), never 3 dB or more | s43 1.54x its bar (3 dB or more), s44 3.60x its bar (3 dB or more) |

Lines that pass: VBench subject_consistency, VBench motion_smoothness (near its bar on the device backend and on CPU; passes on CPU), VBench dynamic_degree, flicker h3 (own mask), luma distance to the start picture f24, luma distance to the start picture f120, luma distance to the last picture, last frame, last frame PSNR, clipping share.

- first pass: PSNR 22.09 / 20.85 / 23.58 (worst frame 84 / 66 / 42) | PCC 0.9040 / 0.8656 / 0.9182 | audio cosine 0.01 / 0.04 / -0.00 (first pass only: these never count as a drop)

The fast tracks are louder than 8 + 3's by 0.8 to 3.4 LU, so part of each sound floor rise follows the level.
VBench imaging_quality (a row, not a line of the rule): 8 + 3 0.7359, fast 3 + 1 0.7123, 3 + 2 0.7179, 3 + 2 with the
colour step 0.7137.

## The look, finding by finding

Read about 23:00 PST 12-16 by a model on the stills, the 2x crops and the motion sheets (`sheets/<arm>-s<seed>-head.png`:
frames 0-8; `sheets/<arm>-s<seed>-face.png`: face crops at frames 15 ... 240), not by a person watching the clips.
A finding counts only where the 8 + 3 side lacks it or has it clearly weaker. Files are in `t2055-<arm>/`.

| arm | seed | finding | frame | file | size |
|---|---|---|---|---|---|
| fast 3 + 1 (fast31a) | 42 | background repaint: the bear's horn turns into a flame, the shelf bottle into a small figure, new point lights on the shelf; 8 + 3 keeps the shapes | 24, 120 | fast31a-s42-crop2x-f24-bg.png, fast31a-s42-crop2x-f120-bg.png | clear |
| fast 3 + 1 | 42 | hands see-through and streaky against the chair; 8 + 3 blurred but solid | 84 | fast31a-s42-fworst.png | slight |
| fast 3 + 1 | 43 | raised fingers streaky and translucent; 8 + 3 fingers defined | 72 | fast31a-s43-fworst.png | clear |
| fast 3 + 1 | 43 | one hand a pale smear | 120 | fast31a-s43-f120.png | slight to clear |
| fast 3 + 1 | 43 | moving sleeve loses its knit; 8 + 3 keeps some | 120 | fast31a-s43-crop2x-f120-subject.png | slight |
| fast 3 + 1 | 43 | background repaint (pot turns into a glowing lamp, a light string appears); 8 + 3 also repaints (two wall lamps, the bear) | 24, 120 | fast31a-s43-crop2x-f120-bg.png | slight, not counted |
| fast 3 + 1 | 44 | new vertical fairy-light string left of the window, light dots above a washed-out bear | 42-120 | fast31a-s44-f120.png, fast31a-s44-crop2x-f120-bg.png | clear |
| fast 3 + 1 | 44 | hands and sleeves heavy smeared blobs (8 + 3 is at rest in that frame, so not like for like) | 42 | fast31a-s44-fworst.png | clear |
| 3 + 2 as the tree runs it (fast32a) | 42 | raised hands half-transparent, smeared into the chair | 84 | fast32a-s42-fworst.png | slight |
| 3 + 2 | 42 | step-shaped notch on the sleeve edge | 120 | fast32a-s42-crop2x-f120-subject.png | slight |
| 3 + 2 | 43 | thin smeared fingers, one hand ghostly; 8 + 3 blurred but solid | 66 | fast32a-s43-fworst.png | slight |
| 3 + 2 | 43 | sleeve knit ribs gone in motion | 120 | fast32a-s43-crop2x-f120-subject.png | slight |
| 3 + 2 | 44 | both hands and sleeves heavily smeared, fingers unreadable (8 + 3 at rest in that frame; its own gesture at frame 120 keeps readable fingers) | 42 | fast32a-s44-fworst.png | clear |
| 3 + 2 | 44 | knit marginally softer | 8 | fast32a-s44-crop2x-f8-subject.png | slight |
| 3 + 2 | 42-44 | background: new lights of the same kind and size as 8 + 3 adds | 24, 120 | bg crops | not counted |
| 3 + 2 with colour step and refine sound (fast32r) | 42 | background repaint: the shelf jar becomes a figurine, a new candle and light dot; 8 + 3 keeps the jar | 24, 120 | fast32r-s42-crop2x-f24-bg.png, fast32r-s42-crop2x-f120-bg.png | clear |
| fast32r | 42 | fingers smeared into the sleeves, a small blocky edge on the sleeve | 84, 120 | fast32r-s42-fworst.png, fast32r-s42-crop2x-f120-subject.png | slight |
| fast32r | 43 | raised hand half-transparent | 66 | fast32r-s43-fworst.png | slight |
| fast32r | 43 | moving sleeve smoother, fewer knit lines | 120 | fast32r-s43-crop2x-f120-subject.png | slight |
| fast32r | 44 | forearms and hands shapeless blobs (8 + 3 at rest in that frame) | 42 | fast32r-s44-fworst.png | clear |

Not found in any arm on any seed: a seam (the vertical edge near the left border is in the start picture and on both
sides), a brightness or colour step in frames 1-8 (the head-shift line the extra arm misses on seeds 42 and 43 is a measured
shift that the stills do not show), a last frame that does not return to the start picture (a shift of
a few pixels cannot be judged from the stills), frozen or mushy lips, face drift. Hair strands: not judged from the
stills (the hair line of the table measures them).
Seen on 8 + 3 only: seed 44, a lamp pops on by the bear in frames 4-8 and the bear is repainted at frame 24; seed 43,
two wall lamps appear that are not in the start picture.

Verdict by the rule (a counted finding on any seed is a miss): fast 3 + 1 misses (background repaint clear on seeds 42
and 44, fingers clear on seed 43, hands clear on seed 44, where 8 + 3 is at rest in that frame, so not like for like); 3 + 2 misses (hands clear on seed 44); 3 + 2 with the colour step misses (background
clear on seed 42, hands clear on seed 44). In words: all three fast recipes smear
fast hand gestures more than 8 + 3 does; fast 3 + 1 also invents background lights and objects, and 3 + 2 with the
colour step repaints the background on seed 42.

## VBench on CPU

The device backend put background_consistency or motion_smoothness within 0.002 of its bar on some recipes, so both dimensions were scored again on CPU for all 12 clips (Beanfield host yyz2-d26u08, CPUs only). A line that was near takes the CPU row's verdict; a line that was not near keeps its device verdict, with the CPU row beside it.

| recipe | dimension | backend | 8 + 3 mean (seed SD) | recipe mean | recipe minus 8 + 3 | bar | row says | the verdict |
|---|---|---|---|---|---|---|---|---|
| fast 3 + 1 | background_consistency | device | 0.9761 (0.0019) | 0.9759 | -0.0002 | 0.9741 | pass, within 0.002 of the bar |  |
| fast 3 + 1 | background_consistency | CPU | 0.9761 (0.0021) | 0.9761 | +0.0000 | 0.9741 | pass, within 0.002 of the bar | **passes** |
| fast 3 + 1 | motion_smoothness | device | 0.9936 (0.0003) | 0.9935 | -0.0001 | 0.9933 | pass, within 0.002 of the bar |  |
| fast 3 + 1 | motion_smoothness | CPU | 0.9936 (0.0003) | 0.9935 | -0.0001 | 0.9933 | pass, within 0.002 of the bar | **passes** |
| 3 + 2 (as the tree runs it) | background_consistency | device | 0.9761 (0.0019) | 0.9711 | -0.0050 | 0.9741 | MISS | **MISSED** |
| 3 + 2 (as the tree runs it) | background_consistency | CPU | 0.9761 (0.0021) | 0.9711 | -0.0050 | 0.9741 | MISS |  |
| 3 + 2 (as the tree runs it) | motion_smoothness | device | 0.9936 (0.0003) | 0.9933 | -0.0003 | 0.9933 | pass, within 0.002 of the bar |  |
| 3 + 2 (as the tree runs it) | motion_smoothness | CPU | 0.9936 (0.0003) | 0.9933 | -0.0003 | 0.9933 | pass, within 0.002 of the bar | **passes** |
| 3 + 2 + colour step + refine sound | background_consistency | device | 0.9761 (0.0019) | 0.9708 | -0.0053 | 0.9741 | MISS | **MISSED** |
| 3 + 2 + colour step + refine sound | background_consistency | CPU | 0.9761 (0.0021) | 0.9714 | -0.0047 | 0.9741 | MISS |  |
| 3 + 2 + colour step + refine sound | motion_smoothness | device | 0.9936 (0.0003) | 0.9934 | -0.0002 | 0.9933 | pass, within 0.002 of the bar |  |
| 3 + 2 + colour step + refine sound | motion_smoothness | CPU | 0.9936 (0.0003) | 0.9934 | -0.0002 | 0.9933 | pass, within 0.002 of the bar | **passes** |

- fast 3 + 1, background_consistency: still within 0.002 of its bar on CPU: recipe mean 0.97606 against 8 + 3's 0.97613 (seed SD 0.00205, bar 0.97408), 0.04 of the seed SD below 8 + 3: passes by 0.00198.
- fast 3 + 1, motion_smoothness: still within 0.002 of its bar on CPU: recipe mean 0.99350 against 8 + 3's 0.99359 (seed SD 0.00031, bar 0.99328), 0.31 of the seed SD below 8 + 3: passes by 0.00021.
- 3 + 2 (as the tree runs it), motion_smoothness: still within 0.002 of its bar on CPU: recipe mean 0.99330 against 8 + 3's 0.99359 (seed SD 0.00031, bar 0.99328), 0.95 of the seed SD below 8 + 3: passes by 0.00001.
- 3 + 2 + colour step + refine sound, motion_smoothness: still within 0.002 of its bar on CPU: recipe mean 0.99338 against 8 + 3's 0.99359 (seed SD 0.00031, bar 0.99328), 0.70 of the seed SD below 8 + 3: passes by 0.00009.

## The card's settings beside each recipe

The 10Eros-Max card (read through a summarising fetch for task #2053, so quotes may not be exact; the card text is at
`/home/smarton/fasth3/data/t1030/card/README.md` line 25, the workflow read in `tt-project/t2040/NOTES.md`).

| setting | the card | 8 + 3 | fast 3 + 1 | 3 + 2 |
|---|---|---|---|---|
| first-pass steps | 8-12 (an older list: 6-8) | 8: as the card | 3: under the card's range | 3: under the card's range |
| sampler | LCM/simple; "Euler/Simple for the turbo" | LCM | Euler | Euler |
| first-pass size | 0.4-0.6 MP | 896x512 = 0.459 MP: as the card | same | same |
| upscaler between the passes | an upscale pass "like in the workflows" (learned latent upscaler) | learned: as the card | same | same |
| second-pass steps | 3 at denoise 0.3 (2 only as a "perhaps", with denoise 0.20 and more first-pass steps) | 3 at 0.3: as the card | 1 at 0.3: under the card | 2 at 0.3: the card's "perhaps", but without its denoise 0.20 and its extra first-pass steps |
| sparsity | 10 % (VSA) or 13 % (SLA) on all blocks from step fraction 0.2 | dense (sparse made still background flicker on this file) | dense | dense |
| x1.3 pixel upscale after a smaller second pass | in the workflow | none (needs a build) | none | none |
| passes | two | two | two | two |

So neither fast recipe is a card recipe: both run 3 first-pass steps where the card asks for 8-12, and fast 3 + 1 runs
1 second-pass step where the card runs 3.

## Speed defaults on, per recipe (serve line 0f426385c2fe, keys as serving sends them)

- On in 8 + 3, fast 3 + 1 and 3 + 2 alike, exact or near-exact: prompt reuse, keyframe reuse, short condition rows, AdaLN tables kept on the
  device (128 rows), norm weights folded (bf16 rounding), the picture decode's chunks joined on the host while the device decodes the next ones, yuv420 export from the
  device, dynamic length per mesh preset, the audio time factor, decode tile overlap 32 (in the base since task #2054).
- Only 8 + 3 LCM: the LCM step on the device (latents rounded to bf16 each step).
- 8 + 3 and fast 3 + 1 return the second pass's sound (their rows are in the tree's table); 3 + 2 Euler has no row, so
  the tree returns the first pass's sound for it. Only fast 3 + 1 gets the colour hold of the second pass (a picture
  setting, not a speed item); 3 + 2 has none. The extra arm switched both on in the job's own process.
- Off in 8 + 3, fast 3 + 1 and 3 + 2 alike: Sol sparse attention (H3_SOL_ATTN=0), the pruned low-fidelity matmul defaults (not on for this
  file), the step cache. The text-only prompt default would list fast 3 + 1, but the request's PROMPT_KEYFRAMES=1
  overrides it.

## Jobs and records

| job | box, route | time (PST, 12-16) | tree | chip clock | host load (1 min) | what |
|---|---|---|---|---|---|---|
| 313 | blx04, broker | 22:36:59-22:42:29 | 0f426385c2fe | 1350 | 73-139 | the same-noise job: 4 arms x seeds 42-44, 12 clips with their sound |
| 315 | blx04, broker | 22:44:32-22:51:45 | 0f426385c2fe | 1350 | 63-121 | 10 at once: 8 + 3, fast 3 + 1, 3 + 2 |

Keys (K = MINIMAX_H3_): 8 + 3: K SAMPLER=lcm, LOWRES_SCALE=2/3, LOWRES_UPSCALE=learned, LOWRES_STEPS=8, REFINE_STEPS=3,
PROMPT_KEYFRAMES=1, H3_SOL_ATTN=0. Fast 3 + 1: SAMPLER=euler, LOWRES_STEPS=3, REFINE_STEPS=1, the rest the same.
3 + 2: fast 3 + 1's keys with REFINE_STEPS=2. Extra arm: 3 + 2 with K REFINE_COLOR=const and the second pass's sound.
Pairs (8 + 3 left, the arm right, labelled, 1280 px), stills, 2x crops, frame sheets and the per-seed tables:
`/home/smarton/fasth3/private/fast-recipes-table/` (`INDEX.txt`, `LOOK.md`). Judge files: `/home/smarton/fasth3/data/t2055/read/<arm>/`.
Scripts: `tt-project/t2055/` (this file is written by `mktable2055.sh`; its numbers are copied from the records).
