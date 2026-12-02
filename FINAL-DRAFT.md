# t1124: the final hand-off `message` as sent (10:25 PST 12-02, run 4225)

---
**HyperFlow at 8 forwards against the authors' code: final**

**In one line:** our HyperFlow loop does the same steps as the authors' code; what made it soft was ours on top: sparse attention (Sol-Attn) on 5 of the 8 forwards by default, and at 10 s the first two forwards at low resolution. Both are off for HyperFlow since [81d383b479ef](https://github.com/tenstorrent/tt-metal/commit/81d383b479ef) (task #1129, on ltx-rt, sulphur told by that task). Nothing more lands from this task.

**Same on both sides (10 items, file:line in DIFF.txt):** plain Euler with no fresh noise, the 9-point grid with shift 12 video / 3 audio, the endpoint r per forward, the (t, r) of video, audio and condition rows, the gate 0.25, the endpoint embedder, the unscaled timestep, adapter scale 1, no guidance, condition rows held at 0.999.

**References (the authors' pipeline and loader, CPU fp32, 448x256, 124 frames, same start noise as the device twins):**
- HyperFlow, hedgehog start frame (ex4 seed 44): ltx-rt with full attention shows the authors' pictures frame by frame, 27.2 dB (31.0 on frames 0-8); tt-metal main 25.2 dB; ltx-rt with Sol-Attn as it was served, 20.3 dB. The state after forwards 1-7 stays within 0.24% to 5.2% of the authors'.
- HyperFlow, text (c4 seed 42): sharpness at frames 0/24/120: authors 870/814/764, ltx-rt full attention 821/779/763, Sol-Attn 472/387/381. With full attention the crops are the same scene and as sharp as the authors'; the Sol-Attn clip is a softer, different picture.
- The slightly soft frames 0-2, the 2 grey levels under the picture at frame 0 and the 1-2 grey levels lost by frame 120 are in the authors' own HyperFlow clip by the same amounts: adapter and base model, not our port.
- LightX2V, start frame: tt-metal main's twin shows the authors' pictures frame by frame (21.0 dB, 25.1 on frames 0-8), with the same colour blobs at the same places from mid clip on: the blobs are the LightX2V adapter at 448x256, not the port. ltx-rt as served before [e1d48ddcc360](https://github.com/tenstorrent/tt-metal/commit/e1d48ddcc360) (Sol-Attn on forwards 3-4): 19.3 dB, no blobs, a softer hedgehog and a smeared sign.
- New, the LightX2V control (ltx-rt [3159993419c8](https://github.com/tenstorrent/tt-metal/commit/3159993419c8) with every speed default switched back, blx04 job 225): 21.1 dB against the authors' (25.1 on frames 0-8), the same as main, and the same colour blobs at the same places and frames. The state after forwards 1-3 is within 0.6% / 1.8% / 6.9% of the authors' (main 0.6% / 1.9% / 7.4%). So with the speed defaults off, LightX2V on ltx-rt is as close to the authors' code as main is; what moved the as-served clip away was those defaults. The job switched them back as a group, so for LightX2V Sol-Attn alone is not isolated (on HyperFlow it is). LightX2V runs full attention by default since [e1d48ddcc360](https://github.com/tenstorrent/tt-metal/commit/e1d48ddcc360).
- LightX2V, text (c4 seed 42): 16.4 dB against the authors' with the defaults switched back, 16.1 on main, 15.0 as served. Same scene and layout, not the same picture: the first forward's velocity is 25% rms off the authors' on main and on ltx-rt alike (8% on the start-frame clip). Not split further; a follow-up is proposed.

**By RULE.txt (written before any clip was opened):** on the 448x256 crops the full-attention HyperFlow twin reads clean and sharp like the authors' clip. The full-size check of the landed fix was task #1129's.

**Ruled out:** every item of the loop above; bf16 latents between forwards (0.2-0.6% of the state); the bf16 adapter merge (task #1135, both adapters); wrong files or set-up (task #1132).

**Open, not checked:**
- LightX2V sharper than HyperFlow at frame 120 at 1344x768, 10 s (158 against 97 on main): not settled. At 448x256, 124 frames on the same start frame the two are nearly level: the authors' clips read 1229 (HyperFlow) and 1245 (LightX2V), ltx-rt 1187 and 1273, main 1192 and 1235. On the text clip the authors' own clips do show a gap (764 against 1278), but their LightX2V clip has colour blobs there, so that number is not clean. So the small references cannot say whether the full-size gap is the adapters or the port; an authors' reference at full size is out of reach on CPU (3 h at 448x256). A follow-up is proposed: full-size device pairs at 124 frames and at 10 s, to split length from size.
- Forward 1's velocity differs from the authors' by 8-11% rms on HyperFlow (block numerics); not split further.
- HyperFlow on the head with the float32 VAE encoder ([07d96d4d2f21](https://github.com/tenstorrent/tt-metal/commit/07d96d4d2f21)): task #1151 reads it.
- An AI read stills, crops and numbers; nobody watched motion.

**Where:** /home/smarton/fasth3/private/hyperflow-8fwd/ on blx04 (index.html: the four-version sheets with difference videos; TABLE.txt; DIFF.txt; pairs/; RULE.txt). Device jobs on blx04: 114, 127, 136, 148, 173, 191, 225 (209 expired in the line with the 09:55 PST reboot and never ran).
