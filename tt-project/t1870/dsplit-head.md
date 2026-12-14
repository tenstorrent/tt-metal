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
