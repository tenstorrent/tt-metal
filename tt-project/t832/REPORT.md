**Low-res first steps on four models: timed rows, the look and VBench (task #832)**

**Short answer.** Running the first forwards at 896x512 saves 0.6-0.7 s on a 6 s clip and 1.4-1.5 s on a 10 s clip with 2 low-res forwards, and more with more of them. Quality differs by model. 10Eros-Max (6 s, 5 seeds) and HyperFlow pass the look and VBench. LightX2V fails the look on 4 of 4 clips (marks drawn on the fox), though VBench is level or better. Standard H3 is mixed: one clear artifact in 4 clips. 672x384 does not pass: small artifacts on 3 of 5 seeds and near-silent audio on 3 of 5. Against NVIDIA's 3.7 s for the 10 s 10Eros-Max clip: 7.50 s by default, 6.13 s with the first 2 of 4 forwards at 896x512, so 2.4 s is still to find.

Sheet with every row, frame sheet and clip: `/home/smarton/fasth3/private/lowres-rows-sheet/index.html`

verdict: PSNR/PCC/audio cosine are a first pass; video: VBench not worse than dense plus a side-by-side look (visible artifacts or tile seams fail); audio: its own quality (loudness, clipping, noise, speech/sync where there is speech) for dense and the arm alike, not similarity to dense; a first-pass miss is reported, never a drop

**How the rows were timed**

- Exabox nodes bh-glx-120-a06u08 and bh-glx-120-a07u02 (Blackhole Galaxy 4x8), quiet, 1344x768, one prompt (a fox walking toward the camera on snow).
- In every row the arms ran as blocks; none alternated. Per arm: 3 warm gens, then 3 timed gens of seed 0 (the row is their median), then the other seeds. Standard H3: 1 timed gen per seed. The first gen of each block pays compiles and is not timed.
- Whole clip = text encoder + denoising + audio + VAE. The export (median 0.27 s on a 6 s clip) is not in it.
- The switch is `MINIMAX_H3_LOWRES_STEPS` with `MINIMAX_H3_LOWRES_SCALE`, off by default: a plain trilinear latent resize and re-noise between the stages. It is on origin/ltx-rt at 3f6678aa7ed (task #848). These rows ran on task #789's head d2306e205dc8 with no code change.
- 10Eros-Max, HyperFlow and LightX2V ran with Sol sparse attention (plain `H3_SOL_ATTN=1`); standard H3 ran dense.

reconcile: per-step x steps + stages = whole clip, residue named

Columns: "start" is the set-up before the first forward (first step end minus one forward). "switch" is the extra time on the first full-size forward after the low-res stage. "rest (VAE)" is encoder + audio + VAE + gaps, with the VAE in brackets. "residue" is the whole clip minus the sum of the terms. All in seconds.

| model, forwards | clip | arm | whole clip | saved | start | low steps | switch | full steps | rest (VAE) | residue |
|---|---|---|---|---|---|---|---|---|---|---|
| 10Eros-Max, 4 | 6 s | default | 4.57 | - | 0.10 | - | - | 4 x 0.816 | 1.20 (0.89) | +0.003 |
| 10Eros-Max, 4 | 6 s | first 2 at 896x512 | 3.94 | 0.63 | 0.14 | 2 x 0.412 | 0.14 | 2 x 0.818 | 1.20 (0.90) | +0.007 |
| 10Eros-Max, 4 | 6 s | first 3 at 896x512 | 3.60 | 0.97 | 0.16 | 3 x 0.414 | in the full step | 1 x 0.971 | 1.23 (0.91) | -0.001 |
| 10Eros-Max, 4 | 6 s | first 3 at 672x384 | 3.24 | 1.33 | 0.14 | 3 x 0.308 | in the full step | 1 x 0.976 | 1.20 (0.89) | +0.006 |
| 10Eros-Max, 4 | 10 s | default | 7.50 | - | 0.13 | - | - | 4 x 1.418 | 1.70 (1.38) | -0.004 |
| 10Eros-Max, 4 | 10 s | first 2 at 896x512 | 6.13 | 1.37 | 0.19 | 2 x 0.623 | 0.15 | 2 x 1.410 | 1.72 (1.40) | -0.001 |
| 10Eros-Max, 8 | 10 s | default | 13.22 | - | 0.12 | - | - | 8 x 1.419 | 1.73 (1.42) | +0.010 |
| 10Eros-Max, 8 | 10 s | first 2 at 896x512 | 11.80 | 1.42 | 0.19 | 2 x 0.630 | 0.14 | 6 x 1.409 | 1.73 (1.42) | +0.027 |
| 10Eros-Max, 8 | 10 s | first 4 at 896x512 | 10.24 | 2.98 | 0.20 | 4 x 0.630 | 0.15 | 4 x 1.413 | 1.70 (1.38) | +0.016 |
| HyperFlow, 8 | 6 s | default | 8.43 | - | 0.09 | - | - | 8 x 0.890 | 1.21 (0.91) | +0.011 |
| HyperFlow, 8 | 6 s | first 2 at 896x512 | 7.85 | 0.58 | 0.16 | 2 x 0.457 | 0.14 | 6 x 0.904 | 1.21 (0.90) | +0.000 |
| HyperFlow, 8 | 6 s | first 4 at 896x512 | 6.93 | 1.50 | 0.14 | 4 x 0.458 | 0.15 | 4 x 0.901 | 1.22 (0.92) | -0.014 |
| HyperFlow, 8 | 10 s | default | 15.54 | - | 0.10 | - | - | 8 x 1.709 | 1.79 (1.46) | -0.014 |
| HyperFlow, 8 | 10 s | first 2 at 896x512 | 14.00 | 1.54 | 0.17 | 2 x 0.807 | 0.13 | 6 x 1.715 | 1.78 (1.46) | +0.026 |
| HyperFlow, 8 | 10 s | first 4 at 896x512 | 12.08 | 3.46 | 0.18 | 4 x 0.806 | 0.11 | 4 x 1.688 | 1.80 (1.46) | +0.018 |
| LightX2V, 4 | 6 s | default | 4.58 | - | 0.11 | - | - | 4 x 0.822 | 1.17 (0.88) | +0.013 |
| LightX2V, 4 | 6 s | first 2 at 896x512 | 3.92 | 0.67 | 0.14 | 2 x 0.401 | 0.15 | 2 x 0.825 | 1.16 (0.88) | +0.011 |
| LightX2V, 4 | 10 s | default | 8.07 | - | 0.16 | - | - | 4 x 1.557 | 1.69 (1.37) | -0.003 |
| LightX2V, 4 | 10 s | first 2 at 896x512 | 6.57 | 1.50 | 0.20 | 2 x 0.701 | 0.15 | 2 x 1.554 | 1.70 (1.39) | +0.008 |
| standard H3, 49 | 6 s | default | 69.73 | - | 0.12 | - | - | 49 x 1.397 | 1.20 (0.89) | -0.047 |
| standard H3, 49 | 6 s | first 24 at 896x512 | 47.40 | 22.34 | 0.18 | 24 x 0.458 | 0.17 | 25 x 1.395 | 1.20 (0.89) | -0.024 |
| standard H3, 49 | 10 s | default (seed 1) | 133.71 | - | 0.12 | - | - | 49 x 2.691 | 1.74 (1.44) | -0.019 |
| standard H3, 49 | 10 s | first 24 at 896x512 (seed 1) | 88.57 | 45.14 | 0.21 | 24 x 0.807 | 0.14 | 25 x 2.684 | 1.78 (1.45) | -0.027 |

- In the "first 3" rows the switch sits inside the one full-size forward: 0.971 and 0.976 s against 0.816 s, so about 0.16 s.
- Standard H3 10 s uses seed 1 for both arms. Seed 0's default gen had 17 compiles on its first step (5.16 s against 2.81 s) and read 135.67 s, which would overstate the saving by 1.8 s. Seed 0 with the arm was clean: 88.73 s.
- Set-up apart from per-forward time: the start is 0.09-0.16 s by default and 0.14-0.21 s with the arm, which sets up two shapes. The switch costs 0.11-0.17 s.
- Other seeds agree with seed 0 within 0.2 s on every row.
- Against task #789's row for the same cell (10Eros-Max 10 s, 4 forwards, timed in an alternating loop: 6.54 s against 7.79-7.86 s, about 1.3 s saved): timed in clean blocks it is 6.13 s against 7.50 s, 1.37 s saved.

**The 4-forward saving term by term** (10Eros-Max 10 s, job 241550)

2 x (1.418 - 0.623) = 1.590 s, minus the 0.150 s switch = 1.440 s expected, against 1.369 s measured. The 0.071 s between them:

| term | s |
|---|---|
| denoising start longer in the arm (0.192 against 0.134) | +0.058 |
| VAE (1.398 against 1.384) | +0.014 |
| encoder (0.204 against 0.194) | +0.010 |
| gaps between stages (0.050 against 0.043) | +0.007 |
| the arm's two full-size steps 8 ms faster each | -0.016 |
| tail | -0.004 |
| audio | -0.001 |
| residue (medians of terms) | +0.003 |

So 0.058 s is the arm's longer set-up, and the rest is run-to-run spread of stages the switch does not touch.

**VAE decode: the first clip against the later clips of each job**

| job | node | clip | compile gen | first clean decode | later clean decodes: median (min-max) |
|---|---|---|---|---|---|
| 241788 | a07u02 | 6 s | 30.45 | 0.89 | 0.90 (0.88-3.00; the 3.00 is a gen with compiles) |
| 241778 | a07u02 | 6 s | 50.38 | 0.88 | 0.89 (0.88-0.90) |
| 241736 | a07u02 | 6 s | 41.02 | 0.98 | 0.91 (0.89-0.95) |
| 241722 | a06u08 | 6 s | 66.05 | 0.88 | 0.88 (0.86-0.90) |
| 241853 | a07u02 | 10 s | 46.76 | 1.43 | 1.44 (1.43-1.45) |
| 241550 | a06u08 | 10 s | 60.23 | 1.41 | 1.40 (1.35-1.44) |
| 241797 | a07u02 | 10 s | 52.30 | 1.84 | 1.45 (1.44-1.51) |
| 241796 | a06u08 | 10 s | 60.32 | 1.46 | 1.39 (1.36-1.42) |

- A quiet exabox node does not show blx04's slow first decode (3.33 s against 1.7-2.0 s under load 120, task #811). After the compile gen the first decode equals the later ones in 5 of 8 jobs; in 3 it is slower by 0.07, 0.07 and 0.39 s.
- Device time against host-side joining: the decode's own profile line reads 0.89 s on the devices for a 6 s clip (8 waves) and 1.42-1.43 s for a 10 s clip (13 waves), against a stage of 0.89-0.90 s and 1.43-1.44 s. So the host side is at most 0.01-0.02 s here. I recorded no finer split per row.

**Quality per arm** (VBench: change against the default in subject consistency, background consistency, imaging quality; mean of the seeds)

| model, clip | arm | seeds | look | VBench | raw audio against default |
|---|---|---|---|---|---|
| 10Eros-Max 6 s | first 2 at 896x512 | 5 | pass: clean on 5 of 5 | +0.004, +0.005, +0.039 | +1.9 LU |
| 10Eros-Max 6 s | first 3 at 896x512 | 5 | pass: clean on 5 of 5 | +0.002, -0.001, +0.051 | +2.0 LU |
| 10Eros-Max 6 s | first 3 at 672x384 | 5 | does not pass: small artifacts on 3 of 5 (green specks on the face, white lines on the legs), harsher look | +0.000, +0.002, +0.056 | -4.6 LU, 3 of 5 near silent |
| 10Eros-Max 10 s, 4 forwards | first 2 at 896x512 | 1 | fine: both soft, arm not worse | +0.004, -0.014, +0.039 | -3.5 LU |
| 10Eros-Max 10 s, 8 forwards | first 2 at 896x512 | 1 | flag: green flare spot on the fox's forehead | +0.006, +0.034, +0.061 | -4.3 LU |
| 10Eros-Max 10 s, 8 forwards | first 4 at 896x512 | 1 | flag: same spot, larger | +0.004, +0.026, +0.079 | -2.8 LU |
| HyperFlow 6 s | first 2 at 896x512 | 2 | pass | +0.006, +0.005, +0.037 | -1.4 LU |
| HyperFlow 6 s | first 4 at 896x512 | 2 | pass | -0.013, -0.003, +0.059 | +2.2 LU |
| HyperFlow 10 s | first 2 at 896x512 | 2 | pass | -0.004, -0.019, +0.045 | -2.6 LU |
| HyperFlow 10 s | first 4 at 896x512 | 2 | pass (a faint green flare over the trees on seed 0) | -0.027, -0.009, +0.030 | +1.0 LU |
| LightX2V 6 s | first 2 at 896x512 | 2 | fail: marks on the fox on 2 of 2 (red strokes on the forehead; a tag-like object on the chest) | +0.015, +0.029, +0.040 | -0.6 LU |
| LightX2V 10 s | first 2 at 896x512 | 2 | fail: marks on the fox on 2 of 2 (green marks and horn-like strokes by the ears, a smeared face) | +0.020, +0.003, +0.063 | +2.8 LU |
| standard H3 6 s | first 24 at 896x512 | 2 | no clear artifact; seed 1 softer and darker | -0.007, -0.021, +0.004 | +1.7 LU |
| standard H3 10 s | first 24 at 896x512 | 2 | flag: seed 0 draws tower-like structures in the tree line; seed 1 clean | +0.013, +0.000, -0.001 | -0.8 LU |

- No tile seams in any clip.
- VBench: no arm is worse than its default beyond what seeds do. Imaging quality is up on every arm but one (-0.001). The largest drops are HyperFlow first 4 on subject consistency (-0.013 at 6 s, -0.027 at 10 s) and standard H3 6 s on background (-0.021). On the 5-seed batch, motion smoothness is 0.9919 and 0.9916 at 896x512 and 0.9896 at 672x384 against 0.9920, and dynamic degree is 0.8-1.0 against 0.8.
- Task #789's own 10 s 10Eros-Max clips (5 seeds) score level with the default: within 0.01 on every mean.
- VBench does not see LightX2V's marks: its scores are level or better while the eyes fail it. By your rule the look decides.
- The low-res arms draw coloured lens-flare spots more often than the default, sometimes on the subject.
- A 10 s Sol clip also changes its picture from run to run for a known reason (task #794's fix is not on ltx-rt), so one-seed 10 s cells are weak evidence.

**Audio**

- Judged by its own quality: no clipped samples in any of the 53 clips; no speech in this prompt; every clip is quiet, the default too (-30 to -51 LUFS raw).
- Raw level against the full-size run, by model at 896x512: between -2.6 and +2.8 LU on the 6 s and 2-seed cells, so not consistently quieter. The 10Eros-Max 10 s clips (seed 0) are 2.8-4.3 LU down.
- After sulphur's served export (task #853): the low-res clips it checked stay about 3.4 LU under the default (raw 3.5), because the export's lift stops at +15 dB and every clip needs more. Task #863 has the cause. I do not call low-res failed on loudness.
- 672x384 is weaker on its own terms: 3 of 5 clips near silent (-42.5, -44.1, -47.6 LUFS).

**Model cards beside what we run** (details and quotes in `tt-project/t832/SOURCES.md`)

- 10Eros-Max: the card advises a first pass at 0.4-0.6 MP, then an upscale pass with a learned latent upscaler and 3 steps. We serve one pass at 1344x768 (1.03 MP), 4 forwards. The arm follows the card: 896x512 is 0.46 MP. 672x384 is 0.26 MP, under the card's range. Difference kept: a plain trilinear resize, not the learned upscaler (task #808 found them level).
- HyperFlow: 8 forwards, shifts 12 and 3, as the card says. The card has no low-res first pass, so the arms are ours. Its claim, "about 3x end to end" (about 60 s against 175 s on 4x H200), is the vendor's own.
- LightX2V 4-step: the repo describes v1.0 (4 steps, video shift 6, audio shift 3); we serve v1.3 with video shift 6 and no audio shift, as sulphur does. No low-res pass on the card; the arm is ours. One README returned HTTP 503 twice and is unread.
- Standard H3: the card says 50 function evaluations, dense attention, 24 FPS. We run the pipeline's 49 forwards (the count HyperFlow's card also gives for the Diffusers baseline), dense, 24 FPS. The arm (first 24 at 896x512) is ours. Its two-pass mode exists through the API only. No speed claim on the card.

**Jobs** (all Nov 27, PST; 12 device jobs, 227 box-minutes; the plan said 10 jobs and 160 expected, 265 at most)

- 10Eros-Max 10 s: 241525 (08:12-08:26, out of time) and 241550 (08:26-08:45), a06u08.
- LightX2V 6 s: 241672 (09:13-09:42, out of time) and 241722 (10:09-10:27), a06u08.
- HyperFlow 6 s: 241678 (09:21-09:49, out of time) and 241736 (10:18-10:30), a07u02.
- Standard H3 6 s: 241682 (09:49-10:18, out of time) and 241778 (10:35-10:54), a07u02.
- 10Eros-Max 6 s: 241788 (10:54-11:09), a07u02. LightX2V 10 s: 241796 (11:04-11:17), a06u08. HyperFlow 10 s: 241797 (11:09-11:23), a07u02. Standard H3 10 s: 241853 (11:23-11:41), a07u02.
- The 4 out-of-time jobs (100 box-minutes) spent their time on a cold first gen; each kept its progress and its rerun finished.
- Scoring, CPU only: 241889 and 241904 on a07u08, 241890 on a07u02; 53 node-minutes.

**Clips and data**

- Clips: `/home/smarton/fasth3/data/exabox/t832-<run>/out/<phase>/t2v_fox_f<forwards>_<arm>_s<seed>.mp4`, copied to the sheet's `mp4/`.
- Tables and rows: `/home/smarton/fasth3/data/t832/table-all.md`, `rows-all.txt`, `vbsum.txt`, `audioq.txt`.

**Not run, and what is left**

- The optional 784x448 cell cannot run without a code change: its latent is 49 wide, and the model's 2x2 patches need an even width. The nearest sizes are 768x448 or 896x512.
- HyperFlow and LightX2V ran with plain Sol, not task #772's schedule picks: those are not on the same branch as the switch yet.
- 3 low-res forwards on 10Eros-Max is measured at 6 s only (3.60 s against 4.57 s).
- Seeds are thin outside the 10Eros-Max 6 s batch (1-2 per cell). LightX2V's fail and the standard H3 and 8-forward flags need 5 seeds before a per-model decision.
- Motion smoothness and dynamic degree are scored for the 10Eros-Max 6 s batch only.
