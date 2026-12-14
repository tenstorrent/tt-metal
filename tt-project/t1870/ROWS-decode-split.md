# ROWS decode split: HyperFlow H3 Flash first + last, one saved terminal latent (task 1870, for ltx-rt-mac)

luma lines are read on raw clips; the serving host corrects them for users

Reading rule (written before the rows): "the authors' decode and the device decode lose the same = the loss is in the latent or common to the VAE; only the device decode loses = our decode; only the MP4 loses = the export; without RGB and raw YUV say decoder plus export."

What was measured: the latent that entered the device's vae.decode (arm v6 of task 1870's own job, seed 42, 243 frames
1344x768, ltx-rt bd5ff4ccf50e) was saved and decoded twice: by the device (as served, plus one float readback) and by the
authors' fp32 VAE on CPU. Four borders at frames 0, 8, 24, 120, brought to one scale with ONE BT.601 conversion
(luma = 255 * (0.299 R + 0.587 G + 0.114 B) on RGB in 0-1; a tv-range Y plane as (Y - 16) * 255 / 219):
(i) authors' fp32 decode, (ii) device float RGB, (iii) raw YUV, (iv) MP4. No brightness correction anywhere.
Still pixels: ONE mask for all borders, the tree's `h3_clip_measures.still_mask` on the raw YUV the way
`picture_offsets` uses it: stored Y planes, the 16 px border dropped, |5x5 mean of frame 24 - 5x5 mean of frame 8| < 3.
"loss" below = frame 120 minus frame 0 (negative = darker); the first picture's luma is on the same mask.

## Rows, arm v6 (first + last picture, with a voice)

Arm v6, seed 42, 243 frames 1344x768. Luma on the 0-255 scale. Still pixels: 80.2 % of the frame. First picture: still 125.77, whole 126.94.

| border | f0 still | f8 still | f24 still | f120 still | f120-f0 still | f0 whole | f8 whole | f24 whole | f120 whole | f120-f0 whole |
|---|---|---|---|---|---|---|---|---|---|---|
| (i) authors' fp32 decode | 124.58 | 120.45 | 119.64 | 118.13 | -6.45 | 125.66 | 121.51 | 120.61 | 118.32 | -7.33 |
| (ii) device float RGB | 124.36 | 120.26 | 119.43 | 117.95 | -6.41 | 125.43 | 121.32 | 120.40 | 118.14 | -7.28 |
| (iii) raw YUV | 124.27 | 120.14 | 119.30 | 117.81 | -6.46 | 125.34 | 121.21 | 120.28 | 118.01 | -7.33 |
| (iv) MP4 | 124.27 | 120.55 | 119.43 | 117.85 | -6.43 | 125.34 | 121.60 | 120.40 | 118.04 | -7.30 |

| per frame | f0 | f8 | f24 | f120 |
|---|---|---|---|---|
| device minus authors, still | -0.22 | -0.19 | -0.21 | -0.18 |
| device minus authors, whole | -0.23 | -0.18 | -0.21 | -0.18 |
| mean abs luma difference, device vs authors | 0.45 | 0.44 | 0.45 | 0.45 |
| PSNR device vs authors, clamped RGB (dB) | 51.40 | 51.13 | 51.28 | 51.24 |
| PSNR device vs authors, luma (dB) | 52.27 | 52.26 | 52.15 | 52.20 |
| (i) authors' fp32 decode minus first picture, still | -1.18 | -5.32 | -6.12 | -7.64 |
| (ii) device float RGB minus first picture, still | -1.40 | -5.51 | -6.34 | -7.82 |
| (iii) raw YUV minus first picture, still | -1.50 | -5.63 | -6.46 | -7.96 |
| (iv) MP4 minus first picture, still | -1.49 | -5.22 | -6.34 | -7.92 |
| raw YUV minus device float RGB, still | -0.09 | -0.12 | -0.13 | -0.14 |
| MP4 minus raw YUV, still | +0.00 | +0.41 | +0.13 | +0.04 |
| clamp effect, whole (after minus before), (i) authors' fp32 decode | +0.00 | +0.00 | +0.00 | +0.00 |
| clamp effect, whole (after minus before), (ii) device float RGB | +0.00 | +0.00 | +0.00 | +0.00 |

Raw YUV over time, still pixels (luma 0-255): f0 124.27, f1 123.43, f2 121.84, f4 121.31, f8 120.14, f16 119.63, f24 119.30, f48 119.11, f96 118.96, f120 117.81, f180 119.32, f242 122.13.

## Rows, arm t6 (the twin without a voice): the device side only, the authors' decode was not run

Arm t6, seed 42, 243 frames 1344x768. Luma on the 0-255 scale. Still pixels: 84.5 % of the frame. First picture: still 127.36, whole 126.94.

| border | f0 still | f8 still | f24 still | f120 still | f120-f0 still | f0 whole | f8 whole | f24 whole | f120 whole | f120-f0 whole |
|---|---|---|---|---|---|---|---|---|---|---|
| (i) authors' fp32 decode | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| (ii) device float RGB | 125.76 | 123.11 | 123.00 | 121.10 | -4.66 | 125.39 | 123.29 | 122.97 | 121.04 | -4.35 |
| (iii) raw YUV | 125.68 | 123.00 | 122.90 | 120.98 | -4.70 | 125.31 | 123.19 | 122.87 | 120.92 | -4.38 |
| (iv) MP4 | 125.69 | 123.24 | 122.98 | 121.05 | -4.63 | 125.31 | 123.40 | 122.94 | 121.00 | -4.32 |

| per frame | f0 | f8 | f24 | f120 |
|---|---|---|---|---|
| device minus authors, still | n/a | n/a | n/a | n/a |
| device minus authors, whole | n/a | n/a | n/a | n/a |
| mean abs luma difference, device vs authors | n/a | n/a | n/a | n/a |
| PSNR device vs authors, clamped RGB (dB) | n/a | n/a | n/a | n/a |
| PSNR device vs authors, luma (dB) | n/a | n/a | n/a | n/a |
| (i) authors' fp32 decode minus first picture, still | n/a | n/a | n/a | n/a |
| (ii) device float RGB minus first picture, still | -1.59 | -4.25 | -4.35 | -6.26 |
| (iii) raw YUV minus first picture, still | -1.68 | -4.35 | -4.45 | -6.37 |
| (iv) MP4 minus first picture, still | -1.67 | -4.12 | -4.38 | -6.30 |
| raw YUV minus device float RGB, still | -0.08 | -0.10 | -0.10 | -0.12 |
| MP4 minus raw YUV, still | +0.01 | +0.23 | +0.08 | +0.07 |
| clamp effect, whole (after minus before), (i) authors' fp32 decode | n/a | n/a | n/a | n/a |
| clamp effect, whole (after minus before), (ii) device float RGB | +0.00 | +0.00 | +0.00 | +0.00 |

Raw YUV over time, still pixels (luma 0-255): f0 125.68, f1 124.84, f2 123.57, f4 123.18, f8 123.00, f16 122.89, f24 122.90, f48 122.93, f96 122.98, f120 120.98, f180 121.30, f242 122.44.

## Which case the rows show

Frame 120 minus frame 0 on still pixels (luma of 255): authors' fp32 decode -6.45, device float RGB -6.41, raw YUV -6.46, MP4 -6.43.
By the reading rule: the authors' decode and the device decode lose the same: the loss is in the latent or common to the VAE, not in our decode. Minus frame 0 on still pixels, authors' vs device: frame 8 -4.14 vs -4.10; frame 24 -4.94 vs -4.93; frame 120 -6.45 vs -6.41.
Same latent, device minus authors on still pixels: frame 0 -0.22 (PSNR 51.4 dB), frame 8 -0.19 (PSNR 51.1 dB), frame 24 -0.21 (PSNR 51.3 dB), frame 120 -0.18 (PSNR 51.2 dB): a small offset of the device decode, the same at every frame, not a loss over time. Against the first picture (125.77 on the mask) frame 0 is -1.18 in the authors' decode and -1.40 in the device decode.
The export adds nothing: MP4 minus raw YUV on the frame 120 minus frame 0 difference is +0.03, and raw YUV minus device float RGB is -0.05.

## What is left

Authors' decode of v6 still runs on yyz2-d26u08 (16 threads, 28 tiles per chunk, chunks in the order 0, 6, 7, 1, then
the rest). Frames not here yet: none. Rows left: border (i) at those frames, its frame 120 minus frame 0,
device minus authors and PSNR at those frames. The mean luma of every frame (auth-luma.json), the whole clip as
float16, meta.json and OUT.sha256 are written at the end of the run (a marker file FRAMES-DONE shows the four frames
are out; to free the CPUs then, stop python pid 3577752 on yyz2-d26u08: the whole clip is the optional part).
Read at 05:03 PST: the last tile line is 112 of 392 at 04:59:50 PST; the pace is 70 s per tile (it was 35 s while the 16 CPUs were ours alone; another job of this task shares them since about 03:07 PST). At that pace frame 120 (tile 84) lands about 04:59 PST, frame 24 (tile 112) about 04:59 PST, the whole clip with every frame's mean luma (auth-luma.json) about 10:25 PST.
Check: `tt-project/harness/bin/ttp detach --check --host yyz2-d26u08 /home/smarton/fasth3-t1870/detach/dsplit1870`
(0 = ended well; last line of /home/smarton/fasth3-t1870/dsplit/out/v6/progress.jsonl shows the unit count of 392). Then
`bash tt-project/t1870/mkrows1870.sh` rewrites this file with the new rows (about a minute per new frame to copy).
Arm t6: the authors' decode was not run (not cheap here: four frames are 4 chunks, 66 min of 16 free threads). To run it
after v6: put out/t6/dump/vae-latent.npy at yyz2-d26u08:/home/smarton/fasth3-t1870/dsplit/in/t6/ and start
`ttp detach --remote yyz2-d26u08 --dir /home/smarton/fasth3-t1870/detach dsplit1870t6 -- bash /home/smarton/fasth3-t1870/dsplit/bin/dsplit26-1870.sh t6 1`.

## Hashes

- Latent v6 (`out/v6/dump/vae-latent.npy`, fp32 [1,24,72,48,84]): file sha256 ef7be4e48c02cc6032fe68bbeaf531853e463a9e081cd49cc6f47e6c26b5d3c5;
  array bytes (`arr.tobytes()`, the value in `dump/decode-split.json`) cb2847b5dbf98b49bada3ed8b270de936c8b5a1549f1538b26e540667ee21e0b.
  Both recomputed on yyz2-d30u08 and on yyz2-d26u08 (and the file hash after each copy).
- Latent t6: file 6266018074b0745426f56e628deeadb351566742fd29831557152b8d566b728c; array bytes a2090e13f987e25913d949afc7710f72e1df6c6f7e3c0a46b57dc7bc1d464d06.
- Device files of v6, as the task recorded them (not recomputed here: 3 GB): device float RGB `dump/vae-rgb-raw.npy`
  508ca5beb4ffbf9bd0a576c11a55966bcea62f98753c109b6725fac00c4fcd16; raw YUV `s42/frames.yuv`
  3531904d5342147f01480f0e9645190002cecb8957edfaeaedf2c6264303eed4; MP4 `clips/v6-s42.mp4`
  dbbf10f4c71d71e442b223878594d42067703070e63f278a5100068f72df0285.
- Authors' VAE weights (fp32, `/home/smarton/fasth3-t1841/lane/models/minimax-h3/vae` on yyz2-d26u08):
  config.json 78f67deec3d63aae807f2bfe7154bc1e26f6372cb20b63265fcbae1b62bb5745;
  diffusion_pytorch_model-00001-of-00003.safetensors 72f4c6be84ac0674f27398cde991dd9d719762f3952c4921aa66b2ce542f6374;
  -00002-of-00003 2e05e8bc23fa4071043e17fd242be8acd0685e781a43987432b2eae925be4198;
  -00003-of-00003 c05d6ac4b1a33de372799d708531da6320f6a3ce6d1ce6d895e770988e004a39;
  diffusion_pytorch_model.safetensors.index.json 15f6d44553c3c616b0dc999920aa784f92ecee7e4201f1f99ac405cfbf3061ca.
- Source: ltx-rt bd5ff4ccf50eb7234ecdc47f401e9c4c3e2b77ae, build key 7521c0d87053 (run on build-a29b7b89691c).
  Authors' side: task 1841's venv on yyz2-d26u08, torch 2.14.0+cpu, diffusers 0.40.0 (`AutoencoderKLMiniMaxH3`),
  VAE module file
  `autoencoder_kl_minimax_h3.py` sha256 4c3c9745ee27d16ff343c4998244bad41cd8f4213f0029cf7ce11ebb6d72ca1b,
  authors' Flash source commit dc67ea77de7795a570a41f98dc97e48f66a5828b (src-flash.commit; the VAE decode itself does not import it).
- Scripts: tt-project/t1870/dsplit1870.py (authors' decode), dsplit26-1870.sh, dsplitbox1870.py/.sh (box-side borders),
  dsplitpull1870.sh, rows-dsplit1870.py, mkrows1870.sh.

## Decode path and export, as read in the source (bd5ff4ccf50e)

1. Latent: `_decode_video` drops the 2016 condition rows (the first picture), `unpatchify_video_tokens` to [1,24,72,48,84],
   then x * latents_std + latents_mean from the VAE config. No other scaling. That tensor is vae-latent.npy.
2. Time: clip_length 17, token_drop 3: chunks of 5 latent frames, each decoded with 2 more (7 latent = 28 frames); the 3
   lead frames are dropped, 17 kept, the last 5 are cross-faded linearly into the next chunk's first 5. 72 latent frames =
   14 chunks = 14 x 17 + 5 = 243 frames; no padding, no end trim. Frames 0 and 8 are chunk 0, frame 24 is chunk 1 past
   the fade, frame 120 is in the fade (0.8 of chunk 6's tail + 0.2 of chunk 7's head).
3. Space: 256 px tiles, overlap at least 64 px (4 x 7 tiles at 1344x768), linear cross-fade; each (chunk, tile) decoded alone.
4. Device, as served (output yuv420): the pixel de-normalize is folded into the last layer so pixels are 2*rgb-1; tiles are
   stitched on the device; clip to [-1, 1] on the device, then the BT.601 kernel (tv range, Y 16-235, CbCr 16-240), uint8
   planar 4:2:0; the 5-frame fade between chunks is done on the host on the uint8 planes.
5. The float dump (vae-rgb-raw.npy) comes from that same VAE object, so it is 2*rgb-1, NOT ImageNet-normalized:
   rgb = clamp((raw + 1) / 2, 0, 1). Checked on the data: against the stored Y plane the mean |difference| is 0.35-0.41
   of a level with this mapping and 18.5-19.8 levels with raw*std+mean. (decode-split.json's "what" text says otherwise.)
6. Export: `export_video_audio_yuv` hands the planar frames to libx264 through PyAV as yuv420p, 24 fps (tree default preset
   ultrafast, crf 20); no colour conversion on the host. The stream carries no colour tags (range and matrix unspecified).
7. Authors' decode: the same `_decode` (the device code is a port of it), fp32, CPU; it returns ImageNet-normalized pixels:
   rgb = clamp(x * std + mean, 0, 1), mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225]. The chunk loop was run with
   the chunks of the four frames first (chunks are independent, so no value changes); each chunk used the authors'
   `_decode_clip` and `_blend`. Device frames reached the rows as float16 (error far below 0.01 of a level in the means).

Authors' decode, frames written so far (sha256, checked after the copy from yyz2-d26u08):

```
bdc068d266fa327a6bb4c9447809fc030a2b38e824efdef9bb0d4c16d8d4dda1  auth-f000-preclamp.npy
768426601bf6bf620bc5b962ac40c5d8100f29605efab78efcc689f8245a2e8b  auth-f000-rgb.npy
4795751ef0d96768746c7eea1cfb967051d997c9a8ee646d19a61a4f8fc45635  auth-f000-vae.npy
322a37bae20c1ba7d550945b3bfef86d3b6fe6519d3e6c647a82a7e84e58a65f  auth-f008-preclamp.npy
de9673de31d87e67feca61dc05dde585db9a71b1cfbbbee641eb04426a368141  auth-f008-rgb.npy
97fdbe8a5261158070e1e3c60fa3be31194332a844af1e14e5a956aeb35a4f23  auth-f008-vae.npy
77bc03843dc076105bad78a4a44d1fb17db573359356eb01e4da153e0e27995d  auth-f024-preclamp.npy
bf32a39a12f54618d279a8b9ee6739debf68ea2874f6c50d8747cdf767d517af  auth-f024-rgb.npy
bbe3a21c32a405ca1ecba022c6cce9587f14a8bea5a9c75ead8ecd08b1c1687c  auth-f024-vae.npy
a1a64ef13651648c556537d8a6d07b1180566681872d91e6cd0c702e0f957bb1  auth-f120-preclamp.npy
773dadb27f105110f8ca6bdc0bae69dd7c6bbe0d76790dc6c80f50cc114fa55d  auth-f120-rgb.npy
3e3ac76b041b9a7bdabd437ea71edeab8a6db95d414eb26a80b954221e6e5fde  auth-f120-vae.npy
```
