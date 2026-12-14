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
