# t884 device results (blx04 broker jobs 955 eros158, 959 hyperflow158, 963 hyperflow243; code head 986a8c96921)

Arms: default (no switch set), off (MINIMAX_H3_LOWRES_STEPS=0), explicit (2 forwards at 2/3, the setting task 832 judged). Seeds 0 and 1; each arm's first clip is untimed.

## eros158

| arm | clips | encoder s | audio s | set-up s | forwards s | denoise other s | decode device s | decode joining s | decode other s | other s | clip s | ms per forward | load | free GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | 2 | 0.19 | 0.05 | 0.45 (0.33-0.57) | 2.84 | 0.02 | 0.46 | 0.48 (0.03-0.92) | 0.33 | 0.05 | 4.86 | 372 / 1049 | 93-95 | 331-333 |
| off | 2 | 0.19 | 0.05 | 0.10 (0.10-0.10) | 4.20 | 0.02 | 0.47 | 0.05 (0.03-0.07) | 0.32 | 0.02 | 5.42 | 1050 | 93-94 | 335-338 |
| explicit | 2 | 0.33 | 0.05 | 0.28 (0.26-0.31) | 2.84 | 0.01 | 0.47 | 0.52 (0.03-1.00) | 0.31 | 0.03 | 4.84 | 373 / 1046 | 85-86 | 342-342 |
arm default seed 0: decode joining 0.92 s (load 93.4, 331.1 GB free): host loaded?
arm explicit seed 1: decode joining 1.00 s (load 84.7, 341.7 GB free): host loaded?

```
does not reconcile: forwards + set-up -1.01 s, clip -0.56 s; the +0.45 s gap is in decode joining +0.43 s (0.05 -> 0.48); run order and host state also move decode joining: the clip changes -0.98 s apart from that
low-res first stage log lines: 7 (4 default + 3 explicit clips; none in off)
```

Timing section of the last clip in the job log (standard e2e script):
```
================================================================================
MINIMAX-H3 PERFORMANCE RESULTS
================================================================================
Task: t2va eros158 explicit seed 1
Image Size: 1344x768
Num Frames: 158 @ 24 fps (6.58 s)
Inference Steps: 5 (4 denoise steps)
sequence_length:47935, bucket:48896, waste:2.0%
DiT Configuration: sp=8 axis 1, tp=4 axis 0
Mesh Shape: (4, 8)
Topology: Ring, 2 links
--------------------------------------------------------------------------------
Text Encoding             |   0.4379s
Denoising (total)         |   3.1624s
Denoising (per step)      |   0.7906s
VAE Decoding              |   1.7908s
Audio Decoding            |   0.0469s
Total Pipeline            |   5.4693s
================================================================================
2026-11-28 04:13:02.053 | INFO     | models.tt_dit.utils.video:finish:275 - Saved: /home/smarton/fasth3/data/t884/out/eros158/explicit_s1.tmp.mp4 (158f @ 24fps,
2026-11-28 04:13:02.055 | INFO     | models.tt_dit.tests.models.minimax_h3.test_t884_drive:test_t884:219 - t884 clip eros158 explicit s1 timed wall 5.4693 secti
2026-11-28 04:13:02.056 | INFO     | models.tt_dit.tests.models.minimax_h3.test_t884_drive:test_t884:225 - t884 cell eros158 done
PASSED
==========================================================================
```

## hyperflow158

| arm | clips | encoder s | audio s | set-up s | forwards s | denoise other s | decode device s | decode joining s | decode other s | other s | clip s | ms per forward | load | free GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | 2 | 0.20 | 0.05 | 0.32 (0.32-0.32) | 8.00 | 0.02 | 0.46 | 0.03 (0.02-0.03) | 0.33 | 0.04 | 9.44 | 406 / 1200 | 52-56 | 411-416 |
| off | 2 | 0.22 | 0.05 | 0.11 (0.11-0.11) | 9.57 | 0.01 | 0.49 | 0.03 (0.02-0.03) | 0.30 | 0.03 | 10.80 | 1197 | 53-55 | 386-398 |
| explicit | 2 | 0.19 | 0.06 | 0.73 (0.25-1.22) | 7.97 | 0.01 | 0.46 | 2.08 (0.04-4.11) | 0.34 | 0.03 | 11.86 | 407 / 1192 | 62-66 | 364-374 |
arm explicit seed 0: wrote 72 AdaLN rows in a steady clip: the arm does not stay in the tables
arm explicit seed 1: decode joining 4.11 s (load 66.5, 363.9 GB free): host loaded?

```
low-res first stage log lines: 7 (4 default + 3 explicit clips; none in off)
```

Timing section of the last clip in the job log (standard e2e script):
```
================================================================================
MINIMAX-H3 PERFORMANCE RESULTS
================================================================================
Task: t2va hyperflow158 explicit seed 1
Image Size: 1344x768
Num Frames: 158 @ 24 fps (6.58 s)
Inference Steps: 9 (8 denoise steps)
sequence_length:47935, bucket:48896, waste:2.0%
DiT Configuration: sp=8 axis 1, tp=4 axis 0
Mesh Shape: (4, 8)
Topology: Ring, 2 links
--------------------------------------------------------------------------------
Text Encoding             |   0.1946s
Denoising (total)         |   8.2395s
Denoising (per step)      |   1.0299s
VAE Decoding              |   4.9047s
Audio Decoding            |   0.0456s
Total Pipeline            |  13.4104s
================================================================================
2026-11-28 04:31:03.816 | INFO     | models.tt_dit.utils.video:finish:275 - Saved: /home/smarton/fasth3/data/t884/out/hyperflow158/explicit_s1.tmp.mp4 (158f @ 2
2026-11-28 04:31:03.818 | INFO     | models.tt_dit.tests.models.minimax_h3.test_t884_drive:test_t884:219 - t884 clip hyperflow158 explicit s1 timed wall 13.4105
2026-11-28 04:31:03.818 | INFO     | models.tt_dit.tests.models.minimax_h3.test_t884_drive:test_t884:225 - t884 cell hyperflow158 done
PASSED
==========================================================================
```

## hyperflow243

| arm | clips | encoder s | audio s | set-up s | forwards s | denoise other s | decode device s | decode joining s | decode other s | other s | clip s | ms per forward | load | free GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | 2 | 0.21 | 0.06 | 0.31 (0.30-0.33) | 14.85 | 0.01 | 0.77 | 0.03 (0.03-0.03) | 0.50 | 0.05 | 16.79 | 703 / 2240 | 98-103 | 394-396 |
| off | 2 | 0.21 | 0.06 | 0.08 (0.07-0.09) | 17.92 | 0.01 | 0.71 | 1.80 (1.03-2.57) | 0.66 | 0.04 | 21.50 | 2239 | 114-119 | 382-395 |
| explicit | 2 | 0.20 | 0.06 | 0.73 (0.28-1.18) | 14.85 | 0.01 | 0.79 | 0.03 (0.03-0.03) | 0.48 | 0.04 | 17.18 | 705 / 2240 | 100-111 | 418-432 |
arm off seed 0: decode joining 2.57 s (load 114.1, 381.5 GB free): host loaded?
arm off seed 1: decode joining 1.03 s (load 118.6, 394.9 GB free): host loaded?
arm explicit seed 0: wrote 72 AdaLN rows in a steady clip: the arm does not stay in the tables

```
does not reconcile: forwards + set-up -2.83 s, clip -4.70 s; the -1.87 s gap is in decode joining -1.77 s (1.80 -> 0.03), decode other -0.17 s (0.66 -> 0.50); run order and host state also move decode joining: the clip changes -2.93 s apart from that
low-res first stage log lines: 7 (4 default + 3 explicit clips; none in off)
```

Timing section of the last clip in the job log (standard e2e script):
```
================================================================================
MINIMAX-H3 PERFORMANCE RESULTS
================================================================================
Task: t2va hyperflow243 explicit seed 1
Image Size: 1344x768
Num Frames: 243 @ 24 fps (10.12 s)
Inference Steps: 9 (8 denoise steps)
sequence_length:73419, bucket:76800, waste:4.4%
DiT Configuration: sp=8 axis 1, tp=4 axis 0
Mesh Shape: (4, 8)
Topology: Ring, 2 links
--------------------------------------------------------------------------------
Text Encoding             |   0.2080s
Denoising (total)         |  15.1473s
Denoising (per step)      |   1.8934s
VAE Decoding              |   1.2909s
Audio Decoding            |   0.0579s
Total Pipeline            |  16.7437s
================================================================================
2026-11-28 04:55:37.508 | INFO     | models.tt_dit.utils.video:finish:275 - Saved: /home/smarton/fasth3/data/t884/out/hyperflow243/explicit_s1.tmp.mp4 (243f @ 2
2026-11-28 04:55:37.511 | INFO     | models.tt_dit.tests.models.minimax_h3.test_t884_drive:test_t884:219 - t884 clip hyperflow243 explicit s1 timed wall 16.7437
2026-11-28 04:55:37.512 | INFO     | models.tt_dit.tests.models.minimax_h3.test_t884_drive:test_t884:225 - t884 cell hyperflow243 done
PASSED
==========================================================================
```

## Audio (raw and through sulphur's export) and output equality
```
eros158       off      s0 raw  -32.7 LUFS peak  -21.1 clip 0.000% lra  2.2 flat 0.02 | lift 15.0* | exp  -17.7 LUFS peak  -6.1 clip 0.000% lra  2.1 crest 13.9
eros158       off      s1 raw  -31.3 LUFS peak  -19.1 clip 0.000% lra  2.5 flat 0.01 | lift 15.0* | exp  -16.4 LUFS peak  -4.1 clip 0.000% lra  2.4 crest 15.4
eros158       default  s0 raw  -32.4 LUFS peak  -21.5 clip 0.000% lra  2.3 flat 0.02 | lift 15.0* | exp  -17.3 LUFS peak  -6.5 clip 0.000% lra  2.2 crest 13.2
eros158       default  s1 raw  -34.0 LUFS peak  -21.7 clip 0.000% lra  2.3 flat 0.01 | lift 15.0* | exp  -19.0 LUFS peak  -6.6 clip 0.000% lra  2.1 crest 14.5
eros158       explicit s0 raw  -32.4 LUFS peak  -21.5 clip 0.000% lra  2.3 flat 0.02 | lift 15.0* | exp  -17.3 LUFS peak  -6.5 clip 0.000% lra  2.2 crest 13.2
eros158       explicit s1 raw  -34.0 LUFS peak  -21.7 clip 0.000% lra  2.3 flat 0.01 | lift 15.0* | exp  -19.0 LUFS peak  -6.6 clip 0.000% lra  2.1 crest 14.5
eros158       default - off s0: raw  +0.3 LU, exported  +0.4 LU, lra  +0.1, crest  -0.7, raw output md5 equal False, picture PSNR 16.948506
eros158       default - explicit s0: raw  +0.0 LU, exported  +0.0 LU, lra  +0.0, crest  +0.0, raw output md5 equal True, picture PSNR inf
eros158       default - off s1: raw  -2.7 LU, exported  -2.6 LU, lra  -0.3, crest  -0.8, raw output md5 equal False, picture PSNR 17.417155
eros158       default - explicit s1: raw  +0.0 LU, exported  +0.0 LU, lra  +0.0, crest  +0.0, raw output md5 equal True, picture PSNR inf
eros158       explicit - off s0: raw  +0.3 LU, exported  +0.4 LU, lra  +0.1, crest  -0.7, raw output md5 equal False, picture PSNR 16.948506
eros158       explicit - off s1: raw  -2.7 LU, exported  -2.6 LU, lra  -0.3, crest  -0.8, raw output md5 equal False, picture PSNR 17.417155
eros158       default s0 untimed against timed: md5 equal True
eros158       off s0 untimed against timed: md5 equal True
eros158       explicit s0 untimed against timed: md5 equal True
hyperflow158  off      s0 raw  -31.3 LUFS peak  -17.9 clip 0.000% lra  1.6 flat 0.01 | lift 15.0* | exp  -16.2 LUFS peak  -3.0 clip 0.000% lra  1.5 crest 15.5
hyperflow158  off      s1 raw  -35.9 LUFS peak  -22.9 clip 0.000% lra  1.0 flat 0.02 | lift 15.0* | exp  -20.9 LUFS peak  -7.9 clip 0.000% lra  0.9 crest 15.2
hyperflow158  default  s0 raw  -32.6 LUFS peak  -21.2 clip 0.000% lra  1.0 flat 0.01 | lift 15.0* | exp  -17.5 LUFS peak  -6.2 clip 0.000% lra  0.9 crest 13.5
hyperflow158  default  s1 raw  -36.7 LUFS peak  -22.0 clip 0.000% lra  2.2 flat 0.01 | lift 15.0* | exp  -21.7 LUFS peak  -7.0 clip 0.000% lra  2.1 crest 16.8
hyperflow158  explicit s0 raw  -32.6 LUFS peak  -21.2 clip 0.000% lra  1.0 flat 0.01 | lift 15.0* | exp  -17.5 LUFS peak  -6.2 clip 0.000% lra  0.9 crest 13.5
hyperflow158  explicit s1 raw  -36.7 LUFS peak  -22.0 clip 0.000% lra  2.2 flat 0.01 | lift 15.0* | exp  -21.7 LUFS peak  -7.0 clip 0.000% lra  2.1 crest 16.8
hyperflow158  default - off s0: raw  -1.3 LU, exported  -1.3 LU, lra  -0.6, crest  -2.0, raw output md5 equal False, picture PSNR 17.546253
hyperflow158  default - explicit s0: raw  +0.0 LU, exported  +0.0 LU, lra  +0.0, crest  +0.0, raw output md5 equal True, picture PSNR inf
hyperflow158  default - off s1: raw  -0.8 LU, exported  -0.8 LU, lra  +1.2, crest  +1.6, raw output md5 equal False, picture PSNR 14.464393
hyperflow158  default - explicit s1: raw  +0.0 LU, exported  +0.0 LU, lra  +0.0, crest  +0.0, raw output md5 equal True, picture PSNR inf
hyperflow158  explicit - off s0: raw  -1.3 LU, exported  -1.3 LU, lra  -0.6, crest  -2.0, raw output md5 equal False, picture PSNR 17.546253
hyperflow158  explicit - off s1: raw  -0.8 LU, exported  -0.8 LU, lra  +1.2, crest  +1.6, raw output md5 equal False, picture PSNR 14.464393
hyperflow158  default s0 untimed against timed: md5 equal True
hyperflow158  off s0 untimed against timed: md5 equal True
hyperflow158  explicit s0 untimed against timed: md5 equal True
hyperflow243  off      s0 raw  -33.6 LUFS peak  -22.9 clip 0.000% lra  4.6 flat 0.01 | lift 15.0* | exp  -18.6 LUFS peak  -7.9 clip 0.000% lra  4.5 crest 13.4
hyperflow243  off      s1 raw  -33.7 LUFS peak  -20.7 clip 0.000% lra  2.4 flat 0.00 | lift 15.0* | exp  -18.7 LUFS peak  -5.7 clip 0.000% lra  2.6 crest 15.3
hyperflow243  default  s0 raw  -33.9 LUFS peak  -22.2 clip 0.000% lra  4.4 flat 0.01 | lift 15.0* | exp  -18.9 LUFS peak  -7.2 clip 0.000% lra  4.3 crest 14.3
hyperflow243  default  s1 raw  -32.7 LUFS peak  -19.1 clip 0.000% lra  3.9 flat 0.01 | lift 15.0* | exp  -17.6 LUFS peak  -4.1 clip 0.000% lra  3.9 crest 15.8
hyperflow243  explicit s0 raw  -33.9 LUFS peak  -22.2 clip 0.000% lra  4.4 flat 0.01 | lift 15.0* | exp  -18.9 LUFS peak  -7.2 clip 0.000% lra  4.3 crest 14.3
hyperflow243  explicit s1 raw  -32.7 LUFS peak  -19.1 clip 0.000% lra  3.9 flat 0.01 | lift 15.0* | exp  -17.6 LUFS peak  -4.1 clip 0.000% lra  3.9 crest 15.8
hyperflow243  default - off s0: raw  -0.3 LU, exported  -0.3 LU, lra  -0.2, crest  +0.9, raw output md5 equal False, picture PSNR 16.967153
hyperflow243  default - explicit s0: raw  +0.0 LU, exported  +0.0 LU, lra  +0.0, crest  +0.0, raw output md5 equal True, picture PSNR inf
hyperflow243  default - off s1: raw  +1.0 LU, exported  +1.1 LU, lra  +1.3, crest  +0.5, raw output md5 equal False, picture PSNR 16.892326
hyperflow243  default - explicit s1: raw  +0.0 LU, exported  +0.0 LU, lra  +0.0, crest  +0.0, raw output md5 equal True, picture PSNR inf
hyperflow243  explicit - off s0: raw  -0.3 LU, exported  -0.3 LU, lra  -0.2, crest  +0.9, raw output md5 equal False, picture PSNR 16.967153
hyperflow243  explicit - off s1: raw  +1.0 LU, exported  +1.1 LU, lra  +1.3, crest  +0.5, raw output md5 equal False, picture PSNR 16.892326
hyperflow243  default s0 untimed against timed: md5 equal True
hyperflow243  off s0 untimed against timed: md5 equal True
hyperflow243  explicit s0 untimed against timed: md5 equal True
```
