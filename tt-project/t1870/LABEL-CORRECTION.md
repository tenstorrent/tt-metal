# Coordinate label of the saved device float artifact (`vae-rgb-raw.npy`): corrected 2026-12-14 03:36 PST

Thread 3c373ad3c8779f4c (ltx-rt-mac note 754ad82f77b7df73). No new render and no device job: the check uses the array
and the logs of broker jobs 109 (arm v6) and 110 (arm t6) on yyz2-d30u08.

## What was wrong

`dump/decode-split.json` (v6 sha256 07e5a41298c3..., t6 2d6b3e0cba91...), the hook comment in `drive1870.py` and the
02:34 PST note 81980bc16a8d7bf0 call the array "ImageNet-normalized RGB ... rgb = clamp(raw * std + mean, 0, 1)".
That label is wrong. The json files are kept as the jobs wrote them; this file is the remap record, kept apart.

## What the array is

`vae-rgb-raw.npy` is in [-1, 1] coordinates: raw = 2*rgb01 - 1, before the clamp.

- display RGB = clamp((raw + 1) / 2, 0, 1)
- the authors' VAE returns ImageNet-normalized pixels; the authors' raw compares with the device raw, before any
  clamp, as 2 * (raw_author * std + mean) - 1, mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225]

The tensors are untouched: v6 `508ca5beb4ffbf9bd0a576c11a55966bcea62f98753c109b6725fac00c4fcd16`,
t6 `2aa2ba918b508f6bbd801ff3c81ea90008473e2df351e8c1fcf273fd34263bcb` (3,009,872,000 bytes each, on yyz2-d30u08 under
`/mnt/raid/smarton/fasth3-d30u08/t1870/out/<arm>/dump/`). No remapped copy was written; every row applies the remap
when it reads the array.

## Evidence

1. Config (source at ltx-rt bd5ff4ccf50e, `pipeline_minimax_h3.py` lines 1340-1357): the driver sets no
   `vae_output_type`, so the default `yuv420` holds, and the VAE is built with
   `pixel_denorm=(MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD)`, `device_stitch=True`, `readback_uint8=False`
   (True only for `uint8`). `vae_minimax_h3.py` `_fold_pixel_denorm` folds scale 2*std and shift 2*mean-1 into
   `proj_out`; the clamp stays after the stitch. These three values are read from the source and the log, not from the
   live object: the jobs did not print the object's attributes (the hook now records them).
2. The decoder really loaded (job logs): v6 `run-1797243142.log` line 174 (02:13:13 PST) and t6 `run-1797243523.log`
   line 140 (02:19:23 PST) both read
   `loading cache at '.../cache/dit/minimax-h3/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c8fc6af4adeba'`:
   the folded (`_pxdenorm`) cache folder, 369 tensors. The same VAE object made the float dump
   (`vae.decode(latents, output_type="float")` after the clip was done).
3. The array against the job's own stored YUV (`s42/frames.yuv`), mean |Y difference| in 0-255 levels, BT.601 tv range:

   | arm | frame | (raw+1)/2 | raw*std+mean | raw min | raw max |
   | --- | --- | --- | --- | --- | --- |
   | v6 | 0 | 0.355 | 19.788 | -1.188 | 1.095 |
   | v6 | 8 | 0.355 | 19.105 | -1.203 | 1.097 |
   | v6 | 24 | 0.355 | 19.020 | -1.180 | 1.075 |
   | v6 | 120 | 0.415 | 18.519 | -1.263 | 1.069 |
   | t6 | 0 | 0.356 | 19.782 | -1.151 | 1.052 |
   | t6 | 8 | 0.356 | 19.473 | -1.151 | 1.089 |
   | t6 | 24 | 0.355 | 19.387 | -1.133 | 1.074 |
   | t6 | 120 | 0.400 | 18.864 | -1.153 | 1.286 |

   Values outside [-1, 1] show that no clamp was applied to the array. Frame 120 lies in a 5-frame cross-fade that the
   served path does on the uint8 planes on the host, which is why its figure is a little higher.
4. With this mapping the device float RGB of arm v6 is within 0.22 luma level (still pixels) and 51.4 / 51.1 dB PSNR
   (clamped RGB) of the authors' fp32 decode of the same latent at frames 0 and 8.

## Bound facts of the artifact (arm v6)

- float shape [1, 3, 243, 768, 1344], float32, channel order RGB, layout B C T H W; whole array min -1.2888,
  max 1.1273, mean -0.1183
- latent in: `vae-latent.npy` [1, 24, 72, 48, 84] float32, file sha256
  `ef7be4e48c02cc6032fe68bbeaf531853e463a9e081cd49cc6f47e6c26b5d3c5`
- frames: 72 latent frames = 14 chunks (5 latent frames each, decoded with 2 more = 28 frames; 3 lead frames dropped,
  17 kept, last 5 cross-faded into the next chunk) = 14 x 17 + 5 = 243 frames; no pad frame, no end trim
- space: 1344x768 as decoded; no pad, no crop, no resize; 256 px tiles, overlap at least 64 px, 4 x 7 tiles
- export: raw planar yuv420 (BT.601, tv range) to libx264 through PyAV, yuv420p, no colour tags, no B-frames;
  time base 1/12288, PTS = 512 x n (n = 0..242), start 0, 24 fps constant, duration 10.125 s; frame n of the MP4 is
  frame n of the float array and of `frames.yuv`
- rows already made with the right mapping: `ROWS-decode-split.md` (the row scripts used (raw+1)/2 from the start; only
  the label text was wrong)
