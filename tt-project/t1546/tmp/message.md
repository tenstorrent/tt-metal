Which decode option adds the fine-text flicker (task #1546): the accuracy setting of the decoder's matrix multiplies and attention. Mystic, hedgehog start picture, seed 44, 4 s = 107 frames, 1344x768; two blx04 jobs, 18:17 and 18:39 EST 12-08.

Answer
- Eight decode settings ran one at a time on the same latent, beside the served control. One carries the flicker: with the decoder's math fidelity at HiFi4, the sign-text flicker our decode adds over the authors' float32 decode goes from +7.3 % to +1.8 %.
- Cost: the warm decode of the 4 s clip reads 0.69 s against 0.51-0.54 s (+0.15 to +0.18 s), in both jobs.
- It does not make the clip shimmer-free. The whole Mystic device clip against the authors' clip goes from +15.3 % to +9.9 % on the sign text and from +13.4 % to +11.0 % on the leaves. What is left sits mostly in the latent, before the decode: on the frames where it can be checked (24-48) the HiFi4 decode of our latent reads at the authors' decode of it on the sign text (-1.8 %; the leaves stay +1.8 % above it, as served).
- By eye I cannot show it: in the frames and x8 difference videos I looked at, the served, HiFi4 and authors' clips look alike. The effect is 0.02-0.03 grey levels of flicker. Only the per-pixel flicker maps show it (see below).

The option
- Key: `H3_VAE_DECODER_MM_FIDELITY=hifi4` in the environment at load. Off value: unset, as served today. The key is read in `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py` on ltx-rt.
- Nothing landed in this task. The landing with background rows is the follow-up.

Rows (flicker in grey levels: sign-text window, leaves window; then sharpness of the text and mean luma)
1. The authors' latent, frames 24-106, against the authors' decode (0.3920, 0.2520, 167.72, 118.92):
   - as served: 0.4205 (+7.3 %), 0.2555 (+1.4 %), 169.80, 118.84
   - HiFi4: 0.3990 (+1.8 %), 0.2515 (-0.2 %), 167.23, 118.65. Passes the rule (text at most +3 %).
   - float output +6.5 %, overlap 64 +6.6 %, host stitch +6.5 %, neighbour stitch +6.4 %: no. Gather stitch, no packing and tiles not side by side give the served bytes.
2. Second latent (our device latent from task #1513, all matmul settings accurate), frames 24-48, against the authors' decode of it (0.3955, 0.2748, 165.32, 119.97):
   - as served: 0.4151 (+5.0 %), 0.2795, 167.89, 119.92
   - HiFi4: 0.3885 (-1.8 %), 0.2797, 165.30, 119.71. The text passes. The leaves are 0.0002 above served: inside the 0.5 % allowance of the first check, but the rule's words here are "leaves not raised", so read strictly the leaves are a tie, not a pass. Over the whole clip (frames 24-106) the leaves go down, 0.2857 to 0.2797.
3. The served and HiFi4 bytes came back the same in the second job (a second process).

Seconds
- Read from the two jobs' own log lines on a busy host (load 40-57): a reading, not a timing. Warm decode, 4 s clip: served 0.507, 0.508, 0.509, 0.509 and 0.536 s (five decodes over the two jobs); HiFi4 0.688, 0.688 and 0.694 s (three).
- First decode after the switch: 6.7 s in the first job, 2.5 s in the second; once per load.
- The 10 s clip was not decoded. If the cost grows with length it is about +0.4 s: an estimate, not measured.
- Where the extra time sits (device or host) is not known: the phase lines are not synced with the device.

Pictures and the method check
- Difference videos (frame minus previous, x8, under each clip): `/home/smarton/fasth3/private/mystic-ref/decode/diff/` (served, HiFi4, and both on the second latent). By eye they look alike.
- Flicker maps: `/home/smarton/fasth3/private/mystic-ref/decode/pairs/t46-map-hifi4.png`, `t46-map-o-hifi4.png`, `t46-map-o-hifi4-whole.png`. Served minus the authors' decode is red on the letter edges; HiFi4 minus served is mostly blue on the letters. HiFi4 flickers less than served in 56 of 82 frame steps on the first latent, 21 of 24 on the second and 56 of 82 on the whole clip. The maps are the same measure drawn per pixel, so they show where and when, not a second proof.
- Side by side crops: `/home/smarton/fasth3/private/mystic-ref/decode/pairs/t46-text-ref-served-hifi4.mp4`.

Not known, and limits
- One seed, one scene, two latents: a reading, not a law. The measure reads crf-17 encodes.
- HiFi4 is about 0.2 grey levels darker than served on both latents (118.65 against 118.84; 119.71 against 119.92). Inside the rule's 0.5. Cause not read.
- Not run, because they have no switch: tile size, chunks in time, the decoder's bfloat16 number format, the bfloat16 casts before stitch and colour conversion, and the 8-bit truncation in the colour kernel.
- HiFi4 with float output together reads +0.5 %, but its decode takes 1.6-1.9 s. Not proposed.
- The rule: `/home/smarton/fasth3/private/mystic-ref/decode/RULE-1546.txt`, sha256 5f29ddcf6656ebd3b2f41ab0b73a746de2568006245fea9b4bc88c2de8d7cbfb, written before any clip. Its addendum (sha256 36da0b6a71707165392d58b9dc7ad1b0b37f7a389e926f3fc4e2de7006d683a0) says "written 18:30 EST" in its text, but its file time is 18:10 EST, before the first job was submitted at 18:17 EST. Neither file was edited.
- Chunk-join fix: commits [988af3f8762d](https://github.com/tenstorrent/tt-metal/commit/988af3f8762d5ea842c8cea3e0182827af38379b) and [1f60777b73a1](https://github.com/tenstorrent/tt-metal/commit/1f60777b73a1718de9c4b0f5ce8f29cd6f610751). Both jobs and task #1513's decode ran with it (tree f0920c13c067 of ltx-rt).

Table: `/home/smarton/fasth3/private/mystic-ref/decode/ROWS-1546.txt`. Options list: `/home/smarton/fasth3/private/mystic-ref/decode/OPTIONS-1546.md`.

Conclusion: the decoder's matmul fidelity carries the fine-text flicker of the decode. HiFi4 takes it from +7.3 % to +1.8 % over the authors' decode, for +0.15 to +0.18 s per decode of the 4 s clip. No other single option does.
