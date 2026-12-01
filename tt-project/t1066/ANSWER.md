**Stream cuts on one box: 8 forwards with Sol, and VAE tile overlap 32** (FastH3 task #1066)

Measured on blx04 at ltx-rt 8f79ff9811f4 (https://github.com/tenstorrent/tt-metal/commit/8f79ff9811f4): Mystic 0.25 (`v1tm025`), 1344x768, warm, 4 clips an arm (hedgehog seeds 42 and 43, owl, alley with a face) after a warm-up clip. Times are seconds the device is busy per clip, without the export. Nothing of ours touched f302, and nothing was changed in serving.

New since my notes of 21:00 PST: VBench is in for all 44 clips. It changes no verdict, and overlap 32 on the 8-forward clip moved from open to pass.

**In short**
- 8 forwards with Sol cannot keep up with a 10 s clip on one box. A start + last-frame clip holds the device 14.86 s (8 dense forwards: 17.46 s). To keep up, a forward would have to take about 1.0 s; it takes 1.86 s dense and 1.38 s sparse.
- 8 forwards with Sol also miss our written quality rule against 8 dense forwards, in all four arms: shimmer is 12-16% above dense, and the limit is 10%. Sol on 8 forwards is not proposed.
- 4 forwards with Sol stays the only measured setting that fits a 10 s clip: 9.06 s as served (task #1065).
- New cut that passes: VAE tile overlap 32 (`H3_VAE_TILE_OVERLAP=32`) shortens the video decode by 0.17 s on a 10 s stream clip and by 0.09 s on a 4 s one, on 4 of 4 pairs each. On the 8-forward Sol clip it passes too and saves 0.16 s. It is a proposal for a wider seed check, not a default.
- Low-res first forwards: not measured here. When my jobs ran, the pipeline had no such path for jobs with a start or last frame. Task #1072 has built and timed it since: 9.34 s to 7.29 s on the 10 s stream clip. Its quality verdict is still open.
- The quality look was made by an AI on stills. Nobody has played the clips or listened to them.

**1. 8 forwards on 10 s clips** (control: 8 dense forwards on the same seeds and frames)

| job | attention | clip | saved | verdict by the written rule |
|---|---|---|---|---|
| start + last frame | dense, 8 forwards | 17.46 s | - | control |
| start + last frame | Sol, 3 dense + 5 sparse | 14.86 s | 2.59 s | miss: shimmer +12.0% (worst clip +29.7%) |
| start + last frame | Sol, 2 dense + 6 sparse | 14.62 s | 2.84 s | miss: shimmer +16.1% (worst clip +26.6%) |
| start frame | dense, 8 forwards | 16.82 s | - | control |
| start frame | Sol, 3 dense + 5 sparse | 14.25 s | 2.57 s | miss: pixel-band noise in the fur window +12.7%, shimmer +12.1% (worst clip +30.8%), sound peaks above full scale on one clip (hedgehog seed 43) |
| start frame | Sol, 2 dense + 6 sparse | 13.97 s | 2.85 s | miss: pixel-band noise in the fur window +12.3%, shimmer +11.8% (worst clip +33.8%), sound peaks above full scale on one clip (hedgehog seed 43) |

- The rule's limit for shimmer and for pixel-band noise: a miss is a mean more than 10% above the control, or one clip more than 25% above. Percentages are the arm against the control, mean of 4 clips.
- Can it keep up: no. It takes 14.0-14.9 s of device time for 10 s of video (about 0.3 s less as served: my driver decodes the audio in 0.39 s, serving in 0.06 s). Even with every cut measured so far the start + last-frame clip would stay above 12 s and the start-frame clip at 11.5-11.8 s, if they add up (not measured together): overlap 32 takes 0.16 s, low-res first 2 forwards with Sol counting them about 2.05 s (as on the 4-forward clip, task #1072), prompt reuse 0.29 s on a repeated request.
- First pass, no gate: PSNR against dense 31.6 and 29.2 dB (start + last frame), 30.4 and 28.0 dB (start frame). Detail is within about 1% of dense in all four arms.
- Background: on the background-stability measure only 1 of 4 pairs (start + last frame) and 2 of 4 (start frame) have enough camera motion to count. In those no arm clip is outside the dense range. That is too few pairs to clear the background, and the arms miss anyway.
- Sound, by level and clipping only: the start + last-frame arms are as dense (-17.6 against -17.8 LUFS, peaks under full scale). On the start-frame arms one clip peaks above full scale (0.8 and 0.5 dBTP; dense -0.4).
- Start + last frame are kept: final frame against the given last frame 28.3 dB (dense 28.7 dB), first frame 27.2 dB (dense 28.0 dB).
- Look, by AI on stills (5 frames of each clip, control above arm, plus fur and face crops): same scene, framing and motion as dense; no artifact or seam that dense lacks. Stills cannot show shimmer, which is what the arms miss on.
- Settings: "Sol, 3 dense + 5 sparse" is what a worker runs when an 8-forward request does not carry `H3_SOL_DENSE_JOB=1` (serving sends it today). "2 dense + 6 sparse" adds `H3_SOL_DENSE_STEPS_JOB=2` to the request (on ltx-rt since https://github.com/tenstorrent/tt-metal/commit/4366b7002057; my jobs set `H3_SOL_DENSE_STEPS=2` at worker start instead).

**2. VAE tile overlap 32** (control: the same clip decoded with the default overlap 64; the decode gets the same input on all 12 pairs)

| clip | attention | video decode | saved | PSNR against the 64 decode | verdict by the written rule |
|---|---|---|---|---|---|
| 10 s, 4 forwards (the stream clip) | Sol, 3 dense + 1 sparse | 1.28 s to 1.11 s | 0.17 s | 44.3 dB | pass, 4 of 4 pairs |
| 4 s, 4 forwards | Sol, 3 dense + 1 sparse | 0.60 s to 0.51 s | 0.09 s | 44.5 dB | pass, 4 of 4 pairs |
| 10 s, 8 forwards | Sol, 3 dense + 5 sparse | 1.28 s to 1.12 s | 0.16 s | 44.9 dB | pass, 4 of 4 pairs |

- Lowest PSNR of a pair: 43.4, 43.0 and 44.0 dB. Shimmer +1.4%, +0.2% and +1.6%; pixel-band noise in the fur window +2.1%, -3.0% and +1.9% (limit 10%). The sound is identical. Final frame against the given last frame: 27.5 against 27.6 dB, 27.7 against 27.8 dB, 28.2 against 28.3 dB.
- Tile borders: across the arm's own tile borders the picture steps by 0.3-0.45 levels of 255 against the default decode, the same as the default decode steps at its own borders (0.35-0.37). Crops at 8 times the contrast show no line.
- Background: the picture differs from the control only by the decode. On the background-stability measure 1 of 4 pairs counts at 10 s (not outside the dense range) and none at 4 s (the task has no dense 4 s clip), so the measure does not clear it by itself; the wider check should carry it.
- The decode is shorter on all 12 clips by the same amount. The whole-clip means of the two 4-forward arms do not show it (9.40 s against 9.29 s, 4.27 s against 4.23 s), because three clips had one slow step outside the decode: a forward of 2.50 s against 1.86 s, a prompt encode of 0.70 s against 0.36 s, a forward of 1.49 s against 0.67 s. I did not look for the cause.
- Setting: `H3_VAE_TILE_OVERLAP=32` in the worker's environment at start (read when the model loads, not per request). Off switch: unset it (default 64).
- A pass on 4 clips is a proposal: the low-res cut once passed 5 seeds and failed 20. A wider seed check comes before any default.

**3. VBench** (control / arm, mean of 4 clips; a miss is the arm more than 1% under the control)

| arm | subject consistency | background consistency | imaging quality | rule |
|---|---|---|---|---|
| 8 forwards, start + last frame, Sol 3 dense + 5 sparse, against 8 dense | 0.9480 / 0.9470 | 0.9461 / 0.9467 | 0.7584 / 0.7564 | holds |
| 8 forwards, start + last frame, Sol 2 dense + 6 sparse, against 8 dense | 0.9480 / 0.9466 | 0.9461 / 0.9463 | 0.7584 / 0.7558 | holds |
| 8 forwards, start frame, Sol 3 dense + 5 sparse, against 8 dense | 0.9468 / 0.9455 | 0.9428 / 0.9418 | 0.7620 / 0.7602 | holds |
| 8 forwards, start frame, Sol 2 dense + 6 sparse, against 8 dense | 0.9468 / 0.9453 | 0.9428 / 0.9412 | 0.7620 / 0.7591 | holds |
| overlap 32, 10 s, 4 forwards Sol, against overlap 64 | 0.9472 / 0.9469 | 0.9455 / 0.9422 | 0.7554 / 0.7553 | holds |
| overlap 32, 4 s, 4 forwards Sol, against overlap 64 | 0.9672 / 0.9673 | 0.9526 / 0.9534 | 0.7622 / 0.7622 | holds |
| overlap 32, 10 s, 8 forwards Sol, against overlap 64 | 0.9470 / 0.9469 | 0.9467 / 0.9452 | 0.7564 / 0.7560 | holds |

- All 44 clips are scored. No arm is more than 1% under its control on any of the three.

**4. Not measured**
- Low-res first forwards (cells lowres1-10s, lowres2-10s, lowres1-4s, lowres2-4s, sol8-lowres2-10s): not runnable in this task, no code path in its tree (https://github.com/tenstorrent/tt-metal/commit/8f79ff9811f4). The cells were retired at 18:58 PST. Task #1072 built the path as a per-request switch, off by default (https://github.com/tenstorrent/tt-metal/commit/ad0eadcc6592, on ltx-rt since 21:24 PST), and timed it on the same kind of clip: 10 s control 9.34 s, 2 low-res forwards 7.75 s, 2 with Sol counting them 7.29 s (saves 2.05 s); 4 s control 4.22 s, 3.83 s and 3.76 s. Its quality verdict is not in yet. 8 forwards with Sol and low-res forwards was not run by either task.
- `H3_VAE_DECODER_MM_FIDELITY=lofi`, the other VAE decode switch: not run. The task's 4 device jobs were used.

**5. The times add up** (start + last frame, 10 s)
- 8 dense forwards: prompt 0.49 + frames 0.14 + set-up 0.14 + 8 x 1.867 + audio 0.39 + video decode 1.28 + rest 0.09 = 17.46 s
- Sol, 3 dense + 5 sparse: 0.36 + 0.12 + 0.14 + 3 x 1.861 + 5 x 1.382 + 0.39 + 1.28 + 0.08 = 14.86 s
- 4 forwards, Sol (the stream clip): 0.35 + 0.12 + 0.12 + 3 x 1.862 + 1 x 1.383 + 0.37 + 1.28 + 0.08 = 9.29 s here, 9.06 s as served (task #1065)
- Start frame, 8 dense forwards: 0.32 + 0.06 + 0.13 + 8 x 1.819 + 0.40 + 1.28 + 0.08 = 16.82 s
- Each sum is within 0.01 s of the clip time. "rest" is what no stage explains.

**6. Gap for the 10 s stream clip** (4 forwards, Sol)
- Today 9.06 s as served: 0.94 s spare against the 10 s it plays, 5.36 s over the 3.7 s target.
- Open cuts, all measured: 2 dense forwards, 0.52 s (passed, task #1065). VAE overlap 32, 0.17 s (passed here). Low-res first 2 forwards, 1.59 s, or 2.05 s with Sol counting them (task #1072, quality verdict open). Prompt-encode reuse, 0.29 s on a request that repeats its prompt and frames (on ltx-rt by default, https://github.com/tenstorrent/tt-metal/commit/a851b7656b8b).
- Closed: 1 dense forward saves 0.95 s but missed on shimmer at 10 s (task #1065). Decoding one clip under the next clip's forwards gives at most 0.15 s (task #1067).
- With the two cuts that passed: about 8.4 s, 1.6 s spare a clip, 4.7 s over the target. With low-res first 2 forwards counted by Sol (it replaces the 2-dense-forward cut), overlap 32 and prompt reuse, if they add up and the low-res cut passes: about 6.6 s, 3.4 s spare, 2.9 s over. Not measured together.
- A user question is a 4 s clip, 4.1-4.3 s of device time on the same chips (task #1067). By this arithmetic that is the spare time of 5 stream clips today, of 3 with the two cuts that passed, and of 2 at 6.6 s.

**Files**
- Page with every clip and every pair (control left, arm right): /home/smarton/fasth3/private/streaming/cuts/index.html
- Numbers per arm: /home/smarton/fasth3/private/streaming/cuts/TABLE.txt
- The rule, written 19:02 PST before any clip was opened: /home/smarton/fasth3/private/streaming/cuts/RULE.txt
- export: the measures ran on lossless encodes (x264 qp 0) of the raw frames. The playable clips and pairs are the /v1 export (x264 ultrafast crf 20, no sharpen). Every comparison is within one export.
