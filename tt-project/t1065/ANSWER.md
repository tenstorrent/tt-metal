**Mystic stream clip on one box: where the time goes, and fewer dense forwards** (FastH3 task #1065)

Measured on blx04 at ltx-rt 9cf21b09f31b: Mystic 0.25 (`v1tm025`), 4 forwards, Sol, start + last frame, 1344x768, warm. Nothing of ours touched f302.

**In short**
- As served today a 10 s clip holds the device 9.06 s and a 4 s clip 3.92 s (you measured 9.2-9.4 s and 4.1-4.3 s on f302).
- `H3_SOL_DENSE_STEPS=2` passes our written quality rule at 10 s and at 4 s, on 4 of 4 pairs each. It saves 0.52 s on a 10 s clip (9.06 s to 8.54 s) and 0.03 s on a 4 s clip. This is the cut I propose for the stream's 10 s clips.
- `H3_SOL_DENSE_STEPS=1` saves 0.95 s on a 10 s clip (8.11 s) but misses the rule there on one check, shimmer, by 1.2%. At 4 s it passes and saves 0.22 s (3.92 s to 3.69 s). At 10 s it is a proposal for your own look at the pairs, not a pass.
- By my arithmetic (10 s of video minus the device time) the spare time of a 10 s chain is 0.94 s per clip today, 1.46 s with 2 and 1.89 s with 1.
- Nothing was changed in serving. The quality look was made by an AI on stills; nobody has played the clips yet.

**1. Time split** (seconds the device is busy per clip, as served today: 3 dense forwards, then 1 sparse)

| stage | 10 s clip | 4 s clip |
|---|---|---|
| prompt encode (text + both frames' vision tokens) | 0.42 | 0.39 |
| start- and last-frame VAE encode | 0.14 | 0.12 |
| forward 1 (dense; about 0.12 s of set-up inside) | 1.98 | 0.78 |
| forward 2 (dense) | 1.86 | 0.68 |
| forward 3 (dense) | 1.86 | 0.68 |
| forward 4 (sparse) | 1.38 | 0.57 |
| audio decode | 0.06 | 0.05 |
| video VAE decode | 1.29 | 0.60 |
| rest | 0.06 | 0.04 |
| whole clip | 9.06 (8.98-9.20, 3 clips) | 3.92 (3.90-3.93, 2 clips) |

- The stages sum to the clip time (within 0.01 s of rounding); what no stage explains is the row "rest".
- Video VAE decode: 0.72 s on the device, 0.56 s other, 0.01 s joining the chunks at 10 s; 0.35 s, 0.24 s and 0.01 s at 4 s.
- After the call, on the host and not device time: the /v1 export, 0.27-0.37 s at 10 s and 0.20-0.22 s at 4 s.
- A dense forward made sparse saves 0.48 s at 10 s and 0.11 s at 4 s.
- Earlier record, start frame only: 8.70 s for the 10 s clip. The 0.36 s between the two is across two runs, not a controlled comparison.

**2. Fewer dense forwards** (control = 3, what serving runs; 4 pairs a cell: hedgehog seeds 42 and 43, owl, alley with a face)

| `H3_SOL_DENSE_STEPS` | forwards | 10 s clip | saved | verdict | 4 s clip | saved | verdict |
|---|---|---|---|---|---|---|---|
| 3 (today) | ddds | 9.06 s | - | control | 3.92 s | - | control |
| 2 | ddss | 8.54 s | 0.52 s (0.42-0.67) | pass, 4 of 4 pairs | 3.89 s | 0.03 s (0.01-0.05) | pass, 4 of 4 pairs |
| 1 | dsss | 8.11 s | 0.95 s (0.92-0.99) | miss: shimmer | 3.69 s | 0.22 s (0.18-0.27) | pass, 4 of 4 pairs |

Seconds are means over the pairs both arms have as steady clips: 3 pairs at 10 s, 2 at 4 s. The others compiled programs once and are left out.

The second clip of a chain (it starts on the first clip's own final frame) took 9.03 s, 8.54 s and 8.41 s with 3, 2 and 1. With 1 its forwards were as in the table (2.10 / 1.38 / 1.38 / 1.38 s), but its prompt encode took 0.58 s instead of 0.36 s: one clip, host side, cause not looked into.

Quality numbers, control / arm, mean of the 4 pairs (per-pair lists in the order hedgehog seed 42, hedgehog seed 43, owl, alley):

| check | 2 at 10 s | 1 at 10 s | 2 at 4 s | 1 at 4 s |
|---|---|---|---|---|
| shimmer, worst tenth (lower is better) | 0.1467 / 0.1437 | 0.1467 / 0.1485: worse | 0.2732 / 0.2675 | 0.2732 / 0.2657 |
| detail (not softer) | -0.5% | -1.1% | -0.3% | -0.4% |
| background: arm swim / control swim, per pair | 0.97, 0.97, 0.94, 0.92 | 0.97, 0.99, 0.89, 0.91 | 1.11, 0.96, 1.00, 1.07 | 1.04, 0.95, 1.04, 0.97 |
| VBench subject consistency | 0.9473 / 0.9470 | 0.9473 / 0.9483 | 0.9454 / 0.9460 | 0.9454 / 0.9462 |
| VBench background consistency | 0.9415 / 0.9430 | 0.9415 / 0.9421 | 0.9451 / 0.9437 | 0.9451 / 0.9448 |
| VBench imaging quality | 0.7548 / 0.7542 | 0.7548 / 0.7538 | 0.7552 / 0.7544 | 0.7552 / 0.7563 |
| final frame against the given last frame, PSNR dB | 28.88 / 28.80 | 28.88 / 28.75 | 28.77 / 28.70 | 28.77 / 28.71 |
| first pass only: PSNR against the control, dB, per pair | 37.3, 36.5, 36.7, 35.4 | 29.6, 30.3, 32.4, 28.5 | 37.0, 35.7, 37.9, 33.3 | 32.2, 29.7, 33.8, 24.0 |

- No arm makes the background swim: every pair's swim is within 11% of the control's.
- The pixel-band check, the sound check and the start-frame check hold in all four cells. Nobody listened to the sound: it is checked by level and clipping only.
- The miss of 1 at 10 s: on the lossless clips shimmer rises in 3 of 4 pairs (owl 0.051 to 0.051, hedgehog seed 42 0.094 to 0.095, hedgehog seed 43 0.095 to 0.098, alley 0.347 to 0.350), and on the /v1 export in 4 of 4 (0.036 to 0.037, 0.064 to 0.068, 0.068 to 0.070, 0.220 to 0.226). The mean rises by 0.0018 against the rule's noise floor of 0.001 (taken from one prompt's two seeds): a narrow miss, but a miss. Every other check holds.
- The look was made by an AI on stills, not by a person on the playing clips: 16 pairs, whole frames and the 3x window from the /v1 export, plus full-size frames from the lossless clips. The arms differ from the control in motion timing and pose (a blink, a raised paw, the camera a little further along), more with 1 than with 2. No arm shows smear, torn edges or a deformed face or hand that the control does not show; the alley woman's small face is malformed in the control too. Chunk joins were checked by a frame-jump measure only. Your own look at the pairs has the last word.
- At 4 s both settings hold on every check. The 4 s noise floors are wide (shimmer 0.023 against 0.001 at 10 s, each from one prompt's two seeds), so a 4 s pass says less than a 10 s one. With 2 the 4 s forward itself saves 0.11 s; the clip total shows only 0.03 s of it over two pairs.

**3. How to set it**
- Today: worker env `H3_SOL_DENSE_STEPS=2` (or `1`). It applies to every Sol clip that worker renders.
- Per request: `H3_SOL_DENSE_STEPS_JOB=2` (or `1`). FastH3 task #1070 put it on ltx-rt (4366b7002057, 19:30 PST 11-30); a worker takes it once sulphur deploys that head. Left out, a request runs as today.
- FastH3 task #1070's own test of the switch measured 9.75 s, 9.01 s and 8.33 s with 3, 2 and 1 (blx04 job 784). That was a longer prompt, 82688 rows against serving's 77824 here, so its clips are longer and its savings larger (0.74 s and 1.42 s). The two were not run side by side; the table above is serving's rung.
- Changing the count between two requests compiles no program. The first clip after a change took 0.01 s longer at 10 s and 0.12 s longer at 4 s (one clip each).

**4. Two things to warm before a stream**
- 4 s clips run in one of two row rungs by prompt length (36864 or 38912 rows). The first clip of a rung in a worker's life compiles about 20 programs: 9.89 s instead of 3.9 s, once. Warm both rungs.
- The first prompt of a new token length in a worker's life compiles 21 programs, once: 13.89 s instead of 9.06 s at 10 s (prompt encode 5.23 s instead of 0.42 s), 4.39 s instead of 3.92 s at 4 s.

**5. Gap to the 3.7 s target for the 10 s clip**
- Today 9.06 s: 5.36 s over. With 2: 8.54 s, 4.84 s over. With 1: 8.11 s, 4.41 s over.
- Open cuts measured here are only these two. Low-res first steps, the VAE and overlap are measured by the sibling tasks.

**Files**
- Page with every pair playable: /home/smarton/fasth3/private/streaming/dense-steps/index.html
- Side-by-side pairs (16 mp4s): /home/smarton/fasth3/private/streaming/dense-steps/pairs/
- Per-clip table and every check: /home/smarton/fasth3/private/streaming/dense-steps/RESULT.txt
- The rule, written before any clip was rendered: /home/smarton/fasth3/private/streaming/dense-steps/RULE.txt
- Stills of the look: /home/smarton/fasth3/private/streaming/dense-steps/look/

export: VBench, the look and the pairs use the /v1 export (x264 ultrafast crf 20, no sharpen); the pixel measures use lossless x264 qp 0 of the same decoded frames. Every arm is compared at one export only. All rows are Sol: ddds (control), ddss, dsss. blx04 jobs 787 (10 s) and 790 (4 s).
