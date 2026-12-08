# Task 1546 notes (run 5855)

Done: step 1 (OPTIONS.md, the list of decode options). Chunk-join fix = 988af3f8762d + 1f60777b73a1, in task 1513's tree.
Facts for the job:
- Tree /home/smarton/fasth3/data/t1437/tree-f0920c13c067 (VAE code = ltx-rt 1c36a9150127), build worktree t1140-land: no build needed.
- 1513's O job (broker job 125): load about 2.5 min, first decode 23.7 s cold, then 0.50 s; control crc32 of the reference latent's
  decode 02a7562c (/home/smarton/fasth3/data/t1513/out/O/reflat-decoded-ours.yuv), rows_sha256 3b83d2f7b47b04ae.
- Reference clip /home/smarton/fasth3/private/mystic-ref/clips/ref-s44.mp4 (text 0.3920, leaves 0.2520); B 0.4205 / 0.2555.
- Second latent: /home/smarton/fasth3/data/t1513/out/O/s44.latent5d.npy; authors' decode frames 0-48
  /home/smarton/fasth3/data/t1513/A/A-s44-f0-48.mp4 (frames 24-48: A 0.3955 text, our decode O 0.4151).
- float decode of a yuv pipeline returns RGB in [-1,1] unclamped: uint8 = round(clip((x+1)/2,0,1)*255).
- Decoder rebuild for hifi4: vae.decoder.deallocate_weights(); vae.decoder_matmul_fidelity = HiFi4; vae.decoder = vae._make_decoder();
  vae.decoder.register_eviction_hook(vae._release_decode_caches); vae.modules = (decoder, image_encoder, video_encoder) non-None.
  vae._release_decode_caches() between switches.
Next: RULE-1546.txt (sha256) before any clip; then run1546.sh + drive_t1546.py + chain1546.sh, device-lint, submit job 1.
