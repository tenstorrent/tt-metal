# t1740 hand-off parts (taken from NOTES.md only)

Source: /home/smarton/fasth3/tt-metal/tt-project/t1740/NOTES.md, last entry 08:10 PST 12-13 (run 6974). Times PST.
Earlier and later values for the same thing: the later one is used, the earlier is marked "earlier".
B1 numbers: grey levels against the start picture, full range, bar 2.0 in size. "ends" = dark end / bright end of the still-pixel fit.

## 1. records
CPU references made with the authors' code from the hedgehog ex4 start picture (1344x768, fp32) exist for: HyperFlow 8 (107 frames = 4.4 s, seeds 44, 42, 43), Flash 6 (107 frames, seeds 44, 42, 43), LightX2V 4 start picture (39 frames, seed 44, blx04, 4 threads, 276.5 min) and LightX2V 4 first+last (39 frames, seed 44).
Same-noise twins of ours (12-07 tree) exist for HyperFlow and Flash; the LightX2V 39-frame twin video is gone (its rows were kept).
No 10 s reference exists for any model (about 125 min a forward at 24 threads for 243 frames). Earlier: no 107-frame LightX2V reference and no 107-frame device clip; both were made later (sections 4b and 4).

## 2. hf8-ref (HyperFlow 8)
- Hardware: CPUs of Beanfield hosts yyz2-d30u08 (seeds 44 and 42) and yyz2-d35u02 (seed 43), by folder names. Authors' code, fp32, 1344x768, 107 frames, seeds 44, 42, 43. Reference and twins share one encode (x264 veryfast crf 17). Step count and shift: not in notes beyond the name "HyperFlow 8".
- B1 at frames 0 / 8 / 24 / 96 (per-frame bright and dark ends: not in notes; only the summaries below):

| seed | authors' code on CPU | ours as served (hfs, 12-07 tree, same noise) |
|---|---|---|
| 44 | -1.66 -2.11 -2.28 -2.10; ends to +0.82/-1.86; worst 2.28 MISSED | -2.24 -2.18 -2.35 -2.14; ends within 0.58; worst 2.35 MISSED |
| 42 | -1.54 -1.93 -1.99 -1.99; ends to +0.93/-1.98; worst 1.99 holds | -2.24 -2.37 -2.31 -2.28; worst 2.37 MISSED |
| 43 | -1.43 -1.62 -1.67 -1.58; ends to +0.93/-1.40; holds | -1.77 -1.91 -1.96 -1.82; holds |

- Seed 44, other arms of ours: hfo -2.36 -2.41 -2.58 -2.46; hfm -2.12 -2.06 -2.23 -2.26; hfv -2.36 -2.41 -2.44 -2.37. Mean Y f0/f8/f24/f96: reference 123.3/123.0/121.8/120.9, ours 122.8/123.1/122.3/120.9.
- Bright end after frame 0: reference -1.3 to -2.0, ours -0.2 to -0.9. Ours is 0.35 to 0.7 darker than the reference at frame 0 on every arm, 0.04 to 0.45 darker at frames 8 to 96.
- Lines A (static text / leaves, frames 24..last, bar 0.15) and B2 (soft vs pic, frames 8 / 24, bar 0.90), reference | ours:

| seed | A ref | A ours | B2 ref | B2 ours |
|---|---|---|---|---|
| 44 | 0.20 / 0.13 | 0.23 / 0.16 | 1.18 / 1.19 | 1.18 / 1.17 |
| 42 | 0.18 / 0.20 | 0.22 / 0.25 | 1.19 / 1.20 | 1.19 / 1.20 |
| 43 | 0.20 / 0.15 | 0.23 / 0.21 | 1.19 / 1.20 | 1.22 / 1.22 |

  B2 holds. The reference itself reads 0.18 to 0.20 on the text (over the bar); ours 0.03 to 0.06 above it.
- Verdict: the authors' code sits at the bar and one seed of three misses; most of the miss is the model's; our part is at most about 0.7 darker at frame 0 (stage to look at: how frame 0 comes out, start-frame encode or VAE decode of the first chunk). Final plan wording: "mostly the model's, ours up to 0.7 darker at frame 0".
- Not known: frame 120 and anything past 4.4 s on a reference; first+last on a reference at this size; a same-noise twin on tree 2714361fe8e8 (twins are of the 12-07 tree). Earlier "lines A and B2 not known" is replaced by the table above.

## 3. flash-ref (Flash 6)
- Hardware: CPUs of yyz2-d30u08 (seed 44), yyz2-c28u02 (seed 42), yyz2-b20u20 (seed 43), by folder names. Authors' code, fp32, 1344x768, 107 frames, seeds 44, 42, 43, same encode. Step count and shift: not in notes beyond "Flash 6".
- B1 at frames 0 / 8 / 24 / 96 (per-frame ends: not in notes):

| seed | authors' code on CPU | ours as served (hfa twin, same noise) |
|---|---|---|
| 44 | -0.96 -4.17 -4.34 -4.31; ends to -1.16/-5.59; MISSED | -1.89 -4.18 -4.49 -4.28; ends to -1.28/-3.73; MISSED |
| 42 | -0.96 -3.45 -3.71 -3.85; ends to -1.16/-4.66; MISSED | -1.08 -4.61 -4.84 -4.71; ends to -2.10/-5.94; MISSED |
| 43 | -1.08 -2.84 -3.04 -3.07; ends to -0.58/-3.49; MISSED | -1.66 -3.42 -3.47 -3.61; ends to -0.82/-3.26; MISSED |

- Lines A / B2, reference | ours: seed 44 A 0.11/0.07 | 0.12/0.09, B2 1.27/1.34 | 1.26/1.32; seed 42 A 0.10/0.11 | 1.88/1.29, B2 1.29/1.35 | 1.23/1.18; seed 43 A 0.11/0.10 | 0.12/0.11, B2 1.30/1.33 | 1.27/1.31. B2 holds. At seed 42 content moves through the windows in ours and not in the reference (not looked at); task 1712's served 243-frame Flash clips read A 1.55 / 0.69 at seed 42 and 4.43 / 3.92 at seed 43.
- Verdict: the darkening after frame 0 (-2.8 to -4.3) is on the authors' code at all three seeds: the model's. Ours is level at seed 44 and 0.4 to 1.2 darker at seeds 43 and 42 after frame 0; at seed 42 the twin does not follow the reference's motion, so its extra darkness may be content, not a shift.
- Not known: same as HyperFlow (frame 120 and past 4.4 s; first+last at this size; twin on tree 2714361fe8e8).

## 4. lx-ref (LightX2V 4)
### 4a. 39-frame read (00:27 PST; header says "not settled"; the 107-frame read below is later)
Reference: task 1185, authors' code, blx04 CPU 4 threads, seed 44, 1344x768, same picture sha fa775f75695ceac3 (39 frames is under the authors' 5 s minimum, lifted in that run). Offset f0/f8/f24/f38 | bright end f8/f24/f38:

| clip | offset | bright end | B1 |
|---|---|---|---|
| authors' code, 39 frames, seed 44 | -0.96 -0.75 -0.87 -0.87 | +0.12 -0.12 -0.12 | holds (0.96) |
| ours served, 243 frames, seed 44 | -1.31 -0.39 -0.48 -0.48 | +1.86 +1.75 +1.98 | holds here (1.98), misses at f120 in 1712 (+2.33) |
| ours served, seed 42 | -1.89 -0.57 -0.57 -0.31 | +3.96 +3.96 +3.96 | MISSED |
| ours served, seed 43 | -1.31 -0.95 -0.99 -0.65 | +1.86 +2.68 +3.26 | MISSED |

Not a same-request pair (39 against 243 frames). Latent read (39-frame device twin, blx04 job 350 of task 1194, commit b6a77fd244e6, 12-03): device start-picture tokens = 0.9937 x reference's (PCC 0.99993); final video latents PCC 0.994 overall (0.9998 at latent frame 1, 0.989 at frames 8-9), std ratio 0.9968 at frame 1 and 1.000 to 1.001 at frames 2-12, mean diff within 0.003. Same start-token ratio on HyperFlow 8 (0.9937 seed 42, 0.9938 seed 43; first latent frame std ratio 0.9935 / 0.9949; mean diff within 0.02 / 0.023). Our frame 0 is 0.1 to 0.9 darker than the reference's on every pair. This is evidence for the start-frame encode, not proof (no decode of these latents then).

### 4b. 107-frame reference (06:55 PST section)
- Hardware and settings: yyz2-c31u02 (bh-glx-803-c31u02) CPUs 40-63, 24 threads, nice 19, fp32. Task 1420's ref1420.py r3 (official Diffusers MiniMax-H3 pipeline), adapter v1.3 unmerged through PEFT, strength 1.0, video shift 6.0, 5 sigma points, 4 forwards. LightX2V start picture, seed 44, 107 frames (4.4 s), 1344x768, start noise from our tree's own call (noise-s44). Why 4 s and not 10 s: 243 frames cost about 125 min a forward (over 8 h for 4), 107 frames about 30 min a forward.
- Times: job started 03:19, render 03:24; forwards saved 04:00:26 (34.7 min), 04:37:36 (37.2 min), about 05:15, 05:57; ended 06:24:54 (FILES.sha256). Later figures: 2081-2512 s a forward, decode 1616 s (about 27 min), peak 187 GB.
- B1, offset f0/f8/f24/f96 | bright end f8/f24/f96 | worst (dark ends per frame: not in notes):
  - reference: -1.31 -1.25 -1.27 -0.85 | -0.12 -0.35 -0.82 | 1.98 (dark end of f96), holds
  - ours as served (243 frames, same frame numbers): -1.31 -0.31 -0.40 -0.49 | +2.10 +2.10 +2.45 | 2.45 MISSED
  - ours raw twin (job 453): -1.19 -0.28 -0.37 -0.29 | +2.45 +2.21 +2.68 | 2.68 MISSED
  - tt-metal main ef845e9e: -1.66 -0.56 -0.62 -0.31 | +3.38 +3.49 +3.96 | 3.96 MISSED
  - Console (adapter v1.2, 243 frames): -0.73 -0.38 -0.64 -0.73 | +0.82 +0.35 +0.47 | 0.82 holds
  - Caveat (08:10): the still-pixel mask uses the last frame; the 243-frame clip reads +1.7 / +1.7 / +2.1 with frame 194 against +2.1 / +2.1 / +2.45 with frame 96.
- Frame-0 fits equal (reference 0.870*pic+13.0, ours 0.867..0.870*pic+13.2..13.5): export step and colour conversion out.
- Lines A / B2 (first.txt): reference soft 1.58 / 1.60, static text 2.59, leaves 1.08 (reference moves: still pixels 39% against 84% in ours, so its line A is motion, no verdict); ours 1.45 / 1.67, 0.14 / 0.13. Console: not in notes.
- Verdict then (06:55): the gain after frame 0 is ours (tt-metal's port, on main and ltx-rt), not the model's with adapter v1.3. LATER (07:50 and 08:03, swap job, 107 frames, seed 44, tip tree 3dba04a274bc, same start noise): our device clip at 107 frames holds (device latent + device decode bright end +1.0 / +0.8 / +0.8, dark -0.7 / -0.6 / -0.3); authors' latent + device decode -0.0 / -0.1 / -0.6; authors' latent + authors' VAE -0.12 / -0.35 / -0.82. 243-frame device latent through the authors' VAE: +1.98 / +1.86 / +2.33 MISSED, own decode +2.45 / +2.21 / +2.68. So the decode carries about +0.35 to +0.47 at 243 frames (+0.1 to +0.2 at 107) and the device latent about +2.0: the gain is in the denoising and comes with the 243-frame length under v1.3. Latents from the same noise: PCC 0.890 (frame 0 0.9997, frame 8 0.954, frame 31 0.783), std ratio 0.999.
- Not known: one seed; reference is 107 frames and the served clip 243 (no same-length authors' row at 243: about 12-14 h, not started); frames past 4.4 s; Console's tree and recipe; results of device 4 s latent through authors' VAE (xdec4s1740), of the length job (n192, n158, n124, seed 44; n107 seed 42; lenc, running) and of task 1757 (v1.2 against v1.3; its 07:15 context: v1.3 gains on our tree, v1.2 holds, same decode path) are open.

## 5. lx-same-model (order 5220 / o715, 03:43 PST)
- Records only, no device job; seed 44, one encode, B1 and whole-frame mean at frames 0, 2, 8, 24, 120, 242. Gain of the bright end of the still-pixel fit after frame 0: main ef845e9eb28a (job 291, 12-02, same noise, lossless frames) +3.1 to +3.7; ours all-off (tree 9cf21b09f31b, arm d) +3.0 to +3.7; ours attention-off (4e1ea29b1714) +2.1 to +2.6; ours as served (2714361fe8e8) +2.0 to +2.3; Console within 0.7 at all three seeds. Frame 0 offset: main and all-off -1.68, served -1.29, Console -0.78. Whole-frame mean moves alike on all.
- Finding: the gain is not from our speed defaults or branch changes; it is in main too. Part (c): no device job named. Main since ef845e9eb28a: 2 commits on the H3 pipeline folder (bcf15a7d3fe6 12-03 limits, cab65f6a3e53 12-07 attention configs), neither on brightness. Not known then: Console's tree and recipe (asked of sulphur); whether the authors' code gains at 107 frames (answered later: it holds, 4b).
- Twins' rows (03:50, seed 44, 243 frames), offset f0 f8 f24 f96 | bright end f8 f24 f96 (frame-0 offsets here differ a little from the line above; notes do not say why):
  - as served (t1712 enc) -1.31 -0.31 -0.40 -0.49 | +2.10 +2.10 +2.45 (missed)
  - served raw twin (t1419) -1.19 -0.28 -0.37 -0.29 | +2.45 +2.21 +2.68 (missed)
  - Console -0.73 -0.38 -0.64 -0.73 | +0.82 +0.35 +0.47 (holds)
  - main ef845e9eb28a -1.66 -0.56 -0.62 -0.31 | +3.38 +3.49 +3.96 (missed)

## 6. Console's deployment against ours (facts of message 5233 and later reads)
| item | Console | ours | same / differs / not known |
|---|---|---|---|
| runner | tt-minimax-h3-fl2va-lightx2v of tt-media-server | not in notes | not known |
| adapter file and version | v1.2 (file name not in notes) | v1.3 (97b775707bb5...), strength 1.0, every row and both references; none v1.2 | differs |
| VAE output (MINIMAX_H3_VAE_OUTPUT) | yuv420 | records say video_format yuv420; our env value not read | same output format; env value not known |
| export preset (TT_VIDEO_EXPORT_PRESET) | superfast | value not in notes | differs (shown not to explain the hold) |
| topology (MINIMAX_H3_TOPOLOGY) | linear | served job clears it (tt-project/t1712/jobB1712.sh l.60), so the tree's default | not known |
| tt-metal branch / commit | commit not in file; testing sheet 12-03: sadesoye/complete_h3_metal_policy (not a public ref of tenstorrent/tt-metal, ls-remote 07:41) | ltx-rt, served tree 2714361fe8e8 (swap job tip tree 3dba04a274bc) | differs; Console commit not known |
| server branch | sadesoye/dit_hyperflow (sheet 12-03) | not in notes | not known |
| steps | not in notes | 4 forwards | not known |
| shift | not in notes | reference uses 6.0; ours as served not in notes (main takes the checkpoint's shift unless one is passed) | not known |
| other | clip 243 frames, seeds 44, 42, 43; B1 offset 0.8, ends 0.7 (holds) | same frames and seeds; offset 1.5, ends 3.8 (2.3, 4.9, 4.1) (misses) | differs |
| other: adapter fold | not in notes | folds in fp32, rounds to bf16 stochastically (seed 0); authors run fp32 unmerged | not known |
| other: start-frame VAE encoder | not in notes | ltx-rt fp32; main bf16 | not known |
Serving project's own setting is v1.3 (as written in notes). Sibling task 1757 (v1.2 against v1.3 on a device): rows open.

## 7. sources
Not in notes: any named official repo, papers or vendor claims. Nearest lines: "official Diffusers MiniMax-H3 pipeline" (ref1420.py r3); fl2va `transformer/` (62 GB) and the fl2v v1.3 adapter fetched from public Hugging Face repos with no token, checked against sha256 lists; "authors' code" throughout.

## 8. model card
Not in notes. Nearest facts: the authors' 5 s minimum (lifted for the 39-frame run); the reference run's settings (shift 6.0, 5 sigma points, adapter v1.3 strength 1.0). No card-against-ours differences, arms or reasons are written down.

## 9. follow-up to file with the final hand-off (not filed yet)
Bisect of our own part at frame 0, no device and no denoise, on a CPU host that is not blx04: (a) encode the hedgehog ex4 start picture with the authors' code and with our pipeline's host path and compare the tokens (ours 0.63% smaller, PCC 0.99993: picture preprocessing or the encoder); (b) decode the device twin's kept rows with the authors' VAE and read B1 beside the reference clip; (c) the reference's final latents with latent frame 1 scaled by 0.9937, decoded, to see what that size does to frame 0.
Later notes: (b) was done (xdec, swap): decode carries little, the LightX2V gain is in the denoising at 243 frames. Planned next (08:03-08:10): first arm MINIMAX_H3_SDPA_MM_FIDELITY=HiFi4 at 243 frames, then the chunk pair of the long length class; 243-frame authors'-code row staged, not started (5.2-14.1 h for four forwards, plus about 55.8 min decode).

## 10. notes sent to the serving project (sulphur)
- b367fb661d0f7ae8 (03:42): "the new number" of the same-model read (text in tt-project/t1740/ROWS-lx-same-model.txt; ran a little over 1000 characters; not resent); asked for Console's tree and recipe. Figures not itemised in NOTES (section 5 holds the read).
- 7dd7377734a5173e (04:05, 888 characters): every row and both references used adapter v1.3 (97b775707bb5...), strength 1.0; none v1.2. Do not resend.
- f799d1ee13835c5d (06:53): the 107-frame reference read, "the new number only"; figures not itemised (section 4b has the read).
- 0940543539d7ebe8 (07:42, `ROWS swap first:`): bright end f8/f24/f96: device latent + device decode +0.9 / +0.8 / +0.8; authors' latent + device decode -0.0 / -0.2 / -0.6; authors' latent + authors' VAE -0.12 / -0.35 / -0.82.
- e518a3f3d165f7c0 (07:48): reply to the serving project; content not in notes.
- 5007b5e3ed1fb828 (about 08:08): `ROWS xdec 243:` to coordinator and serving project; content not itemised (xdec figures: +1.98 / +1.86 / +2.33 authors' VAE, +2.45 / +2.21 / +2.68 own decode).
- RATE notes without id in notes: 06:25 "reference ended"; 07:06 swap rows promised for 08:45. Owed: `ROWS swap:` and `ROWS swap next:` follow-ups.

## 11. "verdict:" first-pass line
No line labelled "verdict:" exists. Nearest: the plan line "Verdict for LightX2V: ..." (step 4 of the 03:05 section, two branches, not a result) and "LightX2V verdict so far" (06:55), quoted in 4b with its later update.
