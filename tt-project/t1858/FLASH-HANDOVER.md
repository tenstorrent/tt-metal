# HyperFlow Flash: FastH3's evidence for project ltx-rt-mac

Written by FastH3 task 1858 on blx04, 00:35 PST 12-14-2026. Each line is marked **measured** (job, box, seed, commit,
path), **guess** or **not found**. Paths without a box name are on blx04 (g15blx04). Times are PST.
All seconds here are YYZ2 dev-box rows (yyz2-d30u08, yyz2-c21u08, yyz2-d35u02; chip clock 1350 MHz where the row
records it, host load beside the row) at the box's own settings. They are not TYO2 160 W rows: those are the serving
project's. This file promises no new experiment.

Update 1, FastH3 task 1864, 00:50 PST 12-14 (records read 00:40-00:49 PST). Changed: Split (the ltx-rt tip is
bd5ff4ccf50e; task 1856 is landed), item a (ours against the authors' bf16 run; the flicker rows of three clips; task
1843's two tables as pointers; task 1859's first bisect rows), item b (where arms A and B stand; the authors' own
limits read from their code), item d (task 1851's numbers), item g (the new tip), item h (the new tip's build key),
item j, the first + last + voice section and "Still to come". Lines new in this update start with **measured 00:50**, **guess 00:50** or
**not found 00:50**.

## Split (agreed 00:00 PST 12-14, on ltx-rt-mac's terms)

- ltx-rt-mac owns the hard diagnosis, the quality decisions and the fix design for Flash.
- FastH3 stays the one writer on branch ltx-rt of tenstorrent/tt-metal and runs the device jobs.
- The serving project (sulphur) keeps serving.
- FastH3's note 160fe9a2657935f1 (sent 23:48 PST 12-13; its text says 12-14 by mistake) proposed the writer the
  other way round. That proposal is withdrawn.
- Writer: FastH3 code tasks on blx04, one per change, each in its own git worktree
  `/home/smarton/fasth3/tt-metal/tt-project/worktrees/t<task>` on a branch `ttp/t<task>-<slug>` cut from
  origin/ltx-rt of tenstorrent/tt-metal.
- Base: the ltx-rt tip. **measured 00:50** It is bd5ff4ccf50eb7234ecdc47f401e9c4c3e2b77ae since 00:31 PST 12-14
  (fetched 00:45 PST; FastH3 task 1856, item g). Before it: dc803793a692cd7a798dd01f82ce621a649d01b4, since 23:43 PST
  12-13. Candidate: the task branch head, rebased onto the tip right before the push.
- Push: only by `ttp push`. It needs `ttp checks --target origin/ltx-rt` 4 of 4, the change-size check and an
  independent review run of the diff.
- Device check before a push: one job on a broker box with both arms in it. Bar: byte-equal clips for an exact
  cut; FastH3's six-part accuracy method for a change that alters the picture.
- Boundary: ltx-rt-mac sends each fix design as a note (what, which files, acceptance rows). FastH3 queues one
  code task per design and answers with the task id. Nothing else writes `models/tt_dit/pipelines/minimax_h3` on
  ltx-rt. FastH3 writes ltx-rt-mac before each push there. Speed changes on the Flash path wait for matched quality.
- Staged work that must survive:
  - FastH3 task 1856 (base pipeline: a clip with a new prompt or voice length builds its rotary tables from the
    distinct coordinates): **measured 00:50** landed, no longer staged. It is bd5ff4ccf50e on ltx-rt since 00:31 PST
    12-14 (item g). FastH3's note 8ac1bcd0f53e2395 told ltx-rt-mac before the push. It is in the base pipeline file,
    outside the Flash files, and bit-equal.
  - FastH3 task 1846 (byte-equal tile-row split of the attention deal): **measured 00:50** still queued at 00:44 PST
    12-14, not begun, no branch, nothing on ltx-rt. Its first step reads task 1843's result and stops if the dense
    attention kernel is named as a port difference.
  - FastH3 task 1811: local branch `ttp/t1811-flash-4-step-dense-exact-cuts-in-the-den` at 6f13574f12fe (exact
    cuts, not pushed).
  - FastH3 task 1850: branch `ttp/t1850-flash-first-last-keep-rope-tables-index-` at fe2fca32a947 (its landed part
    is 6c3371f0f70e; the rows table lives only at fe2fca32a947).
  - The trees, weights and caches of item h.
- Sample storage: blx04 `/home/smarton/fasth3/data` and `/home/smarton/fasth3/private`; on the boxes FastH3's own
  folders under `/mnt/raid/smarton` (item h).
- ltx-rt-mac's note 77400dbb2bbde6a2 names requirement files on the Mac. FastH3 cannot read files on the Mac.

## Records that differ from the order's figures (the record wins)

- Flicker of still areas, ours over the authors' fp32 clip, 4 steps: 1.30 times with no codec loss (0.693 against
  0.534 grey levels), 2.11 times on our export's encode. The earlier 3.85 compared two different encodes.
- The compared text clip is 107 frames (4 s), not 10 s.
- FastH3 task 1842 is landed (dc803793a692), not open.
- 14.64 / 16.01 / 16.28 s are FastH3 task 1809 job j7 on yyz2-d30u08 (commit 4065f4f71152), not rows of
  STAGE-TABLE-1707.md. Task 1842's twin (10.35 s) is at padded length 77824; only the voice rows are at 79872.
- Joining in the decode is 0.30 s for 4-step dense text (0.31 on seed 42), not 0.34.
- The owner was told: exact work ends at 9.3-9.5 s on text and 10.2-10.5 s on first + last (FastH3 task 1832).
  "8.3-8.6 s" is in no record; the nearest is exact plus the two-thirds first forward, 8.25-8.4 s (estimate).
- "5.7-22 times stock" flicker belongs to sparse on forwards 2-6 with forward 1 dense, text with a still camera
  (FastH3 task 1762). Sparse on all 6 forwards (FastH3 task 1736) reads 1.8-2.4 times on first + last.
- The reference-size scaling lines are in diffusers 0.40.0 (`before_encoder.py` lines 220 and 490), not in the
  authors' repository.
- The bf16 group bisect is FastH3 task 1859, not part of task 1843. It had no rows at 23:58 PST 12-13. Its first
  rows came at 00:27 PST 12-14 (item a).
- The build key of ltx-rt 33060df8d39f, 6c3371f0f70e and dc803793a692 is 7521c0d87053, not a29b7b89691c. The
  device checks on yyz2-d30u08 and yyz2-c21u08 ran each head's Python tree over the C++ build a29b7b89691c (item h).

## a. Against the authors' code

Short names: T = `/home/smarton/fasth3/tt-metal/tt-project`, ROWS = `/home/smarton/fasth3/data/flash-authors-ref/rows`.

- **measured** Set-up (FastH3 task 1792; T/t1792/NOTES.md:8, :31-34, :47, :86). Authors' code at dc67ea77, fp32 on CPU, through our wrapper T/t1517/ref1517.py. Compare scripts in T/t1792/: cmp1792.py, clipcmp1792.py, cmpref1792.py, flick3-1792.py. Clip: text case st1 (cafe prompt), seed 42, 1344x768, 107 frames (4 s), dense. Ours: device of yyz2-c21u08, ltx-rt tree 46dfa072d6a5. Authors' runs: CPU of yyz2-c21u08.
- **measured** 6 steps (job t1792text-1214003947; ROWS/text-forwards.txt:7-10). Video velocity PCC by forward 0.9977 0.9503 0.9261 0.9352 0.9244 0.9046; relative error 6.83 31.46 38.21 35.70 38.54 43.24 %. Final latent 0.8801; final audio latent 0.9897.
- **measured** 4 steps (job t1792text4-1214005736; ROWS/text4-forwards.txt:7-10). Video velocity PCC 0.9976 0.9238 0.9322 0.9144; relative error 6.85 38.94 36.62 41.11 %. Latent after forwards 1-4: 1.0000 0.9900 0.9034 0.8757. Audio velocity 0.9988 0.9968 0.9937 0.9773; final audio latent 0.9879. Clip PSNR 16.30 dB (ROWS/text4-clip-dense.txt:5).
- **measured** Sigma grid against the authors' 1 - timestep: largest gap 0.000000. Start noise: 0.0000 % off on the host; 0.1661 % (video) and 0.1656 % (audio) as the device's bf16 input (ROWS/text-forwards.txt:2-6).
- **measured** bf16 control: the authors' code in bf16 against their fp32, 4 steps, same case, CPU of yyz2-c21u08 (ROWS/text4bf16f2.cmpref.txt:1-2). Forward 1: PCC 0.999563, relative error 2.92 %. Forward 2: PCC 0.977664, 21.02 %, from an input 0.18 % off; latent after it 0.997112. Our forward-1 error is 2.4 times that run's (T/t1792/NOTES.md:493).
- **measured** The authors' own bf16 against their fp32 over 4 forwards (same clip and seed, the authors' code on yyz2-c21u08's CPU; /home/smarton/fasth3/data/flash-authors-ref/rows/text4bf16f4.cmpref.txt): velocity PCC 0.999563 0.977664 0.967141 0.957256, relative error 2.92 21.02 25.49 29.05 %, latent after forwards 1-4 0.999998 0.997112 0.963342 0.950516. Ours against their fp32: 0.9976 0.9238 0.9322 0.9144, final latent 0.8757.
- **measured** Flicker of still areas, ours over the authors' fp32 clip, 4 steps (frames 24-106, the 20 % of 16x16 blocks that move least, 754 blocks): 1.30 times with no codec loss (0.693 against 0.534 grey levels, x264 qp 0; /home/smarton/fasth3/data/flash-authors-ref/rows/bf16-flicker/lossless.txt), 2.11 times with both on our export's encode (0.229 against 0.109, x264 ultrafast crf 20; /home/smarton/fasth3/data/flash-authors-ref/rows/bf16-flicker/one-encode.txt). The earlier 3.848 (/home/smarton/fasth3/data/flash-authors-ref/rows/text4-clip-dense.txt:9) compared two different encodes and is withdrawn.
- **measured 00:50** Ours against the authors' own bf16 run, 4 steps, same clip and seed 42 (FastH3 task 1792, driver T/t1792/vsbf16-1792.sh at f4f0b5be602d, CPU of yyz2-c21u08, 00:26 PST 12-14; ROWS/text4-vs-bf16-forwards.txt:7-10; ours = job t1792text4-1214005736, tree 46dfa072d6a5; authors' bf16 run = ref-text-s42-f4-bf16, ended about 00:18 PST after 122.9 min). Video velocity PCC by forward 0.9978 0.9266 0.9328 0.9155; relative error 6.47 38.26 36.47 40.86 %. Latent after forwards 1-4: 1.0000 0.9904 0.9051 0.8780 (relative error 0.47 13.80 43.07 48.82 %). Audio velocity 0.9988 0.9960 0.9888 0.9602; final audio latent 0.9804. Against their fp32 the final latent is 0.8757. So ours is as far from their bf16 (1 - PCC 0.122) as from their fp32 (0.124), while their bf16 is 0.050 from their fp32. Task 1792's earlier line "bf16 explains about 40 %" is withdrawn (T/t1792/NOTES.md, notes at 00:35 PST): nearly all of our distance is the port's own, about a tenth lies along their bf16 shift. Sparse arms against their fp32, final latent: 0.8462 (forwards 2-3 sparse) and 0.8447 (forwards 2-4 sparse).
- **measured 00:50** Flicker of still areas on three clips, 4 steps, seed 42 (task 1792, T/t1792/flick3-1792.py, CPU of yyz2-c21u08, sent 00:24 PST 12-14; frames 24-106, the 20 % of 16x16 blocks that move least, 754 blocks; grey levels; in brackets the ratio to the authors' fp32). Three ways to pick the still blocks: from the authors' fp32 clip / from all three clips / each clip's own.
  - No codec loss (x264 qp 0; ROWS/bf16-flicker/lossless.txt): authors' fp32 0.534 / 0.585 / 0.534; authors' bf16 0.587 (1.10) / 0.596 (1.02) / 0.549 (1.03); ours 0.693 (1.30) / 0.621 (1.06) / 0.596 (1.12).
  - All on our export's encode (x264 ultrafast crf 20; ROWS/bf16-flicker/one-encode.txt): fp32 0.109 / 0.136 / 0.109; bf16 0.134 (1.23) / 0.130 (0.96) / 0.105 (0.97); ours 0.229 (2.11) / 0.170 (1.25) / 0.156 (1.44).
  - x264 defaults crf 23, beside TT Console LightX2V (ROWS/bf16-flicker/console.txt): fp32 0.063 / 0.100 / 0.063; bf16 0.087 (1.37) / 0.101 (1.01) / 0.068 (1.08); ours 0.147 (2.32) / 0.154 (1.54) / 0.106 (1.67); Console 0.620 / 0.260 / 0.190.
  - Reading (task 1792's): bf16 alone does not make the flicker. It gives a quarter to a third of our extra over fp32; the rest is the port's own. The codec multiplies the gap: 1.30 with no loss becomes 2.11 on our encode.
- **measured** FastH3 task 1843 (yyz2-d30u08, tree 721c4cfd08d2, same case, 6 steps; T/t1843/NOTES.md:144-297; rows /home/smarton/fasth3/data/flash-drift/t1843/cmp/). Step values equal exactly. Arms, relative error at forward 1 / at forward 2 fed with the authors' forward-1 output: default (job 042) 6.83 / 17.8 %; no AdaLN tables (043) identical; HiFi4 (052) 4.79 / 15.8 %; authors' prompt rows (053) 6.74 / 17.6 %; HiFi4, exact math and those rows (055) 4.82 / 17.4 %. Per block against the authors' bf16: 2.1-2.3 % in blocks 2-17, 31.7 % at block 43, 7.28 % at the output, 2.3-3.7 times the control everywhere. No single block is at fault.
- **measured 00:50** Task 1843's two tables, pointers only (task 1843 sends them to ltx-rt-mac itself on thread a63c65cbf6b9ebc4; text clip, seed 42, 6 steps, tree 721c4cfd08d2, yyz2-d30u08, folder /mnt/raid/smarton/fasth3-t1843; notes T/t1843/NOTES.md):
  - Forward-1 per-block table: note c9c70816f1d40058. Files on blx04: /home/smarton/fasth3/data/flash-drift/t1843/cmp/T-f1-dev-vs-afp32.txt and T-f1-dev-vs-abf16.txt; copy ROWS/t1843-per-block-f1-dev-vs-afp32.txt. Against the authors' fp32, ours / their bf16 control: block 0 2.73 / 0.83 %, block 43 30.91 / 13.80 %, proj_out 6.83 / 1.98 %.
  - Block 0 input table, tensor by tensor: note d8b917cb2f2d2131 (stamp corrected to 00:29 PST by note aa444558eea30ad7). Broker job 070 on yyz2-d30u08 (arm dev-b0in, rc 0, 89 s). Files: cmp/ROWS-block0-inputs-f1.txt, cmp/b0in.txt, cmp/b0in-rope.txt; copy ROWS/t1843-block0-inputs-f1.txt. Relative error, ours / control: start latent 0.166 / 0 %; text encoder rows 1.163 / 0; proj_in 0.475 / 0.166; audio proj_in 0.468 / 0.166; token refiner 2.16 / 0.62; time embedding 0.000047 %; modulation rows 0.23-0.55 / 0.16-0.44; RoPE cos and sin bit-equal; block 0 output text 2.16, video 2.73, audio 1.71 / 0.70, 0.83, 0.34. Task 1843's reading: the inputs carry about 3 times the bf16 error, but most of block 0's excess is made inside block 0; time embedding, RoPE and modulation are clean.
  - Forward 2, each side fed the authors' forward-1 output: authors' bf16 against fp32 17.18 % (PCC 0.984967) from an input 0.064 % off, at forward 1 1.97 % (0.999809): cmp/ref-bf16-vs-fp32-f2.txt. Ours 17.8 % (0.98398), HiFi4 15.8 %. So our excess over their bf16 is at forward 1: 6.83 % (HiFi4 4.79 %) against 1.97 %.
  - Forward-2 per-block table against the authors' bf16 (cmp/T-f2-dev-vs-abf16.txt; on disk, not yet in a note of task 1843): block 0 1.93 %, 10 2.22, 19 3.08, 30 9.88, 40 31.7, 46 36.6, norm_out 41.9, velocity 23.1 % (PCC 0.9727).
  - Job 067 (HiFi4 with half-block points) never ran: task 1843 withdrew it at 00:03 PST while it was queued (the box reported a device down from 23:48 PST).
- **guess 00:50** Task 1843 open: the forward-2 per-block table against the authors' fp32 (cmp/T-f2-dev-vs-afp32.txt) about 01:00-01:10 PST; the arm that feeds the authors' block input into our block 0 (broker job 074 on yyz2-d30u08, sent 00:36 PST, driver at d429b5a43d26; tables cmp/T-f1-dev-b0feed-vs-afp32.txt and -abf16.txt); the six-forward bf16 control about 02:15-02:40 PST 12-14.
- **measured 00:50** The bf16 bisect by module group, FastH3 task 1859: first table at 00:47 PST 12-14, ROWS/bisect-bf16-groups.md (the authority; notes T/t1859/NOTES.md, scripts T/t1859/ at aa36139d4572). Authors' code at dc67ea77 on the CPU of yyz2-c21u08, folder /mnt/raid/smarton/fasth3-t1859, rows file rows.txt there; 4-step text, seed 42. **A small clip, not the 10 s case**: 192x320, 22 frames, 420 picture tokens (the full case has 28,224). One group computes in bf16, the rest in fp32; the patched forward with nothing cast is bit-equal to the fp32 run. Relative error of the video velocity against the fp32 run: forward 1 / forward 2 on its own latent / forward 2 on the fp32 latent:
  - control, the authors' bf16 run (norms + attention + feed-forward + context + token stream): 2.49 / 7.39 / 4.80 %
  - token stream between blocks (residual adds): 2.12 / 6.02 / 2.37 %
  - attention (to_qkv, attention, to_out): 1.66 / 5.18 / 3.45 %
  - norms: 1.19 / 2.76 / 1.57 %
  - feed-forward: 0.67 / 2.34 / 1.53 %
  - context embedder and token refiner: 0.56 / 1.41 / 0.46 %
  - proj_in and the audio projections (fp32 in the control): 0.48 / 1.71 / 1.06 %
  - proj_out (fp32 in the control): 0.19 / 0.22 / 0.20 %
  - time embedders (fp32 in the control): 9.50 / 15.34 / 11.67 %
  - Task 1859's reading: the groups combine like independent noise (root of the sum of squares 3.07 / 8.84 / 4.75 % against the control's 2.49 / 7.39 / 4.80 %); no pair interacts. Keep exact, in this order: time embedders (our port computes them on host in float64; task 1843's block 0 read shows 0.000047 %), the token stream, attention. At full size on record: 2.9 % at forward 1, 21.0 % at forward 2 from an input 0.18 % off (ROWS/text4bf16f2.cmpref.txt).
  - Stopped by its stop rule at 00:38 PST after 10 arms (task 1792's flicker read above): the norm split, the five groups switched on together, the larger clip (384x640, 39 frames) and the full-size case were not run.
- **guess 00:50** From the same table, not measured: with the token stream exact the control would read about 1.8 / 5.4 %; with stream and attention exact about 1.2 / 3.2 %. Whether the ranking holds at full size (67 times more tokens) is not answered.
- **not found** "Queued 23:35 PST" for the bisect: in no record (ordered 23:23 PST).

## b. Reference port difference (FastH3 task 1841)

Short name: N = `/home/smarton/fasth3/tt-metal/tt-project/t1841/NOTES.md`.

- **measured** The authors scale a picture reference to a 2048-pixel short edge, upscaling included: first.png 1344x768 -> 3584x2048 -> latent 128x224 -> 7168 reference rows. Set in diffusers 0.40.0, modular minimax_h3, before_encoder.py:220 and :490, which the authors' code runs on (N:75-77). Seen in a run: the authors' render stopped at 22:16 PST 12-13 on our noise file, shape (1, 24, 1, 48, 84) against their draw (1, 24, 1, 128, 224) (N:73-74).
- **guess** The authors' sequence is about 88,300 tokens (estimate, N:77).
- **measured** Our port keeps the clip's size: reference_resize_mode="match", 1344x768 -> latent 48x84 -> 1008 rows; pipeline_minimax_h3.py:3096 refuses any other mode (N:77-78). Device dump of the same request: broker job 022 on yyz2-d30u08, 89.8 s, 6 forwards, rows video 1008 + 72576, audio 510 + 810, 76001 tokens; tree b5fe2096ada7, build a29b7b89691c; out /mnt/raid/smarton/fasth3-t1841/dev/out/a2-s42 (N:117-124).
- **measured** Request: Flash ref2va, 243 frames, 1344x768, 6 forwards dense, references first.png and voice.wav, seed 42. It is arm a2 of FastH3 task 1808 (N:3-5). That arm's voice likeness on our port: 0.518 / 0.579 / 0.563 against a line of 0.68 (/home/smarton/fasth3/tt-metal/tt-project/state/runs/7227/result.json, metrics).
- **guess** Whether 7 times fewer reference rows move the voice likeness: unknown (N:78-79).
- **not found 00:50** Compare rows of arm A or arm B: none yet. Neither render has ended a forward; the compare script tt-project/t1841/cmp1841.py has never run.
- **measured 00:50** Arm B, the like-for-like first forward (authors' code with `--reference-image-short-edge 768`, seed 42, out ref-voice768-s42): on the CPU of yyz2-d30u08, /mnt/raid/smarton/fasth3-t1841, since 22:37:45 PST 12-13; at block 20 of 50 at 00:22:31 PST 12-14, 347 s a block (/home/smarton/fasth3/data/flash-voice-authors/watch/last.txt).
- **guess 00:50** Arm B's forward 1 ends about 03:20 PST 12-14. The compare against our job 022 dump follows it.
- **measured 00:50** Arm A, the authors' code as released (6 forwards and decode, seed 42, out ref-voice-s42): moved to yyz2-d26u08, folder /home/smarton/fasth3-t1841 (job upd1841), after the coordinator's word of 23:58 PST 12-13 that no new CPU render of ours starts on yyz2-d35u02 tonight. Not started: its weights fetch was at file 3 of 6 (sha256 ok) at 00:37 PST (N:186-210, :263-267). Fall-back: yyz2-c21u08, /mnt/raid/smarton/fasth3-t1841 (job upc1841).
- **guess 00:50** Arm A: render start about 01:20 PST, the full run about 09:45 PST 12-14 (6 forwards at an estimated 76 min each), sound and voice likeness after that.
- **measured 00:50** The authors' own settings and limits, read from their code at dc67ea77 (N:252-259): Euler, video shift 12, sound shift 3, 6-step sigmas 1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0 (schedule.py:24-33). Picture reference at a 2048 short edge in the Python package (README.md:208), while the ComfyUI node's `ref_image_size` defaults to `match`. References: up to 9 pictures, 3 videos, 3 sound clips, 12 in all; a sound reference needs a picture or a video (cli.py:102-103). A start or last picture together with references is refused (cli.py:206-209). Reference sound rows are never noised, t == r == 1 (schedule.py:70). Weights ref2va_bf16 at revision 6834923e. The authors make no claim that a voice identity is kept: the line of 0.68 is ours (FastH3 task 1808).
- **not found** A file and line for the scaling inside the authors' own repository: the notes name only the diffusers file. The full path of pipeline_minimax_h3.py is not in the notes either.

## c. Where the seconds go for the 10 s 1344x768 clip

Roots: D = /home/smarton/fasth3/data, P = /home/smarton/fasth3/private. Device seconds a clip; "load" = host 1-minute load; seeds 42-44 unless named; chip clock only where a record gives it.
- **measured** 6-step dense, text: 13.89 s (median), padded 73728, load 20.5-20.7. FastH3 task 1801, job t1801t1-001803, yyz2-c21u08, 16:18 PST 12-13, commit 46dfa072d6a5 on build a29b7b89691c. D/flash-4step/rows/rows.txt:6-8, 38.
- **measured** 6-step dense, first + last: 14.80 s, padded 77824, load 29.7-29.9. Job t1801e1-002639, same box and commit, 16:27 PST 12-13. Same file:21-23, 48.
- **measured** 4-step dense, text, padded 73728: 9.79 s (task 1801, same job, load 31.5-34.5; same file:12-14, 40); 9.76 s (FastH3 task 1815, job t1815a1-024749, yyz2-d30u08, 18:47 PST 12-13, commit 5d358a126b6f, load 16.4-20.2; D/flash-4step-twothirds/rows.txt:18); 9.83 s (FastH3 task 1811, job ab, yyz2-c21u08, seeds 42 / 44 / 45, commit 79d8c58b378a; D/flash-kernel-cuts/SPLIT-1811.md:10).
- **measured** 4-step dense, first + last, padded 77824: 10.51 s in task 1801 (load 30.2-30.8; rows.txt:27-29, 50) and task 1815 (load 11.9-14.0; twothirds rows.txt:21).
- **measured** two-thirds first forward at 4 steps, text: 8.62 s against the twin's 9.76 (task 1815, load 13.9-16.7; twothirds rows.txt:18); 8.59 s against 9.81 over seeds 42-51 (FastH3 task 1839, job t1839a1-051237, yyz2-d30u08, 21:50 PST 12-13, commit 0443ec2fe0de, load 10-17; same file:174). First + last: 9.37 s against 10.51 (line 21).
- **measured** stage split, 4-step dense text, task 1801: 4 forwards x 2.045 s (seed 42: 8.16 s), set-up 0.14, video decode 1.40: device 0.80, joining 0.30 (the coordinator's figure was 0.34), other 0.26 on seed 42. rows.txt:12, 40-45; P/best-timings/FLASH-LEFT.md:15. Task 1811: 4 x 2.033 + set-up 0.218 + video decode 1.399 + audio 0.059 + rest 0.021 = 9.829 s.
- **measured** chip clock (1350 MHz asked): task 1811's profile header reads 1241 (D/flash-kernel-cuts/red.t1811c1.txt:19). FastH3 task 1844 (broker job 006, yyz2-c21u08, load 32-38): 1350 at clip start, lowest chip 1106-1168 mid-clip (FLASH-LEFT.md:253-293). Job logs of tasks 1801, 1815, 1839 hold no clock.
- **measured** 14.64 / 16.01 / 16.28 s are not in P/audio-ref/STAGE-TABLE-1707.md (the coordinator named it; it holds LightX2V rows of FastH3 task 1707, blx04). They are FastH3 task 1809, job j7, yyz2-d30u08, 20:00 PST 12-13, commit 4065f4f71152, 6 forwards, first + last: plain twin 14.64 (padded 77824, load 5.4-6.5), voice with the block-table floor 16.01 (79872, load 5.2-6.1), picture sheet with the floor 16.28 (79872, load 8.5-12.2). No clock in that log. D/flash-ref-overhead/ROWS-floor.md:103-104, note-rows.txt, jobs/t1809-j7.log.
- **measured** the same three on commit 56e843dbbcb0: 14.66 / 15.98 / 16.19 s (FastH3 task 1842, broker job 024, yyz2-d30u08, 22:26 PST 12-13, load 6.8-16.3, clock highest 1350, lowest 1225-1350). ROWS-floor.md:100-102.
- **measured** 4 forwards with a voice, task 1842 job j2 (broker job 007, yyz2-d30u08, 21:51 PST 12-13, commit 721c4cfd08d2, clock highest 1350): twin 10.35 s (padded 77824; the coordinator's figure was 79872; load 13.6-14.2; lowest clock 1256); voice with the floor 11.21 s (79872; load 7.5-8.4; 1337); floor off 11.95 s (79872; load 8.8-10.1; 1275). ROWS-floor.md:105-107; jobs/t1842-j2.log.
- **measured** 4 forwards with a picture sheet, job j3 (same tree, load 55-60): 11.52 s with the floor, 12.18 s off (seeds 43, 44), twin 10.34 s. ROWS-floor.md:108-110.

## d. What is left toward 8.0 s

Record: FL = /home/smarton/fasth3/private/best-timings/FLASH-LEFT.md (FastH3 tasks 1807, 1832, 1844, 1851). Seconds a clip on 4-step dense text unless said. Rows E = same bytes, L = changes the picture.
- **measured** start: text 9.76 s (1.76 s over 8.0), first + last 10.51 s (2.51 s over); FastH3 task 1815, job t1815a1-024749, yyz2-d30u08, seeds 42-44, commit 5d358a126b6f. FL:212.
- **guess** E1, attention deal split at tile rows, byte-equal: 0.20-0.27 s text, at most 0.10 s first + last. Estimate from a non-exact arm's 51 ms a forward. Not built; design /home/smarton/fasth3/data/t1743/DESIGN-1743.md. FL:171.
- **measured** E2, the author's to_qkv grid kept byte-equal: 0 as built (code read, FL:295-307). Trial in FastH3 task 1851 (broker job 032, yyz2-c21u08, 23:28 PST 12-13, seeds 42 and 44, padded 73728): to_qkv (6,6,16) and to_out (8,8,8) are byte-equal and no faster. FL:309-333.
- **measured 00:50** Task 1851's rows (done; T/t1851/NOTES.md, T/t1851/results.jsonl, table script T/t1851/rows1851.py): broker job 032 on yyz2-c21u08, 23:28-23:33 PST 12-13, 278 s, rc 0, tree 721c4cfd08d2 on build a29b7b89691c, Flash 4-step dense text, 10 s 1344x768, seeds 42 and 44 behind one unmeasured clip an arm. The four forwards of a clip: as served 8.079 s (first block, host load 26) and 8.164 s (last block, host load 48); to_qkv (6,6,16) 8.095 s, byte-equal; to_out (8,8,8) 8.160 s, byte-equal; to_qkv (4,6,20) 8.112 s, not byte-equal; to_out with M 12 does not fit L1 (1440 KiB against 1428 KiB), not run. No arm is faster than the served block spread, so nothing of it goes to ltx-rt and the gap to 8.0 s stays 1.76 s. Job 027 before it failed at test collection (exit 6, 11 s, the device never opened). First + last was not run.
- **guess** E3 max-pass fixed cost 0.04-0.05 s, E5 K-wait relay 0.01-0.05 s, E7 attention state in L1 up to 0.06 s: together 0.05-0.1 s expected. FL:173-177.
- **guess** E4 decode kernel fold 0.03-0.10 s, likely the low end. FL:174.
- **measured** E6 set-up: 0.005-0.04 s on text (window 0.171 s), first + last 0.09-0.13 s (window 0.545 s). FastH3 task 1844, broker job 006, yyz2-c21u08, 21:55 PST 12-13, seeds 42 / 44 / 45, tree 79d8c58b378a on build a29b7b89691c. FL:253-293. FastH3 task 1850 landed part of it on ltx-rt (commits 0030bbca542e, 6c3371f0f70e): first + last set-up 0.05-0.07 s shorter, byte-equal on 7 clips (broker job 025, yyz2-c21u08).
- **measured** E11 skip thrown-away decode frames: 0.007 s, byte-equal, shelved (tag t1812-frame-skip-shelved). FL:181.
- **guess** E8 0-0.03 s; E9 0.064 s (first + last, repeated pictures); E10 0.04 s (new prompt); E12 fused norm 0.05-0.07 s; E13 at most 0.16 s; E14 at most 0.03 s. FL:178-184.
- **guess** P1 chip power limit 160 -> 190 W: 0.3-0.6 s, up to about 1.1 s, bytes unchanged. Not FastH3's to set. FL:191.
- **measured** L1 two-thirds first forward: 1.14 s less (task 1815), 1.22 s over seeds 42-51 (FastH3 task 1839); text 8.59-8.62 s. On ltx-rt as a per-job key, off by default, text jobs only (FastH3 task 1847, commit 33060df8d39f). Text waits on the owner. FL:197.
- **measured** L2 skipping the max pass: 0.49 s, but no picture (section e). FL:83, 198.
- **guess** end points (FL:208-216): exact only 9.3-9.5 s text (9.59-9.71 without E1; about 9.45-9.5 after tasks 1844 and 1851, FL:305), 10.24-10.46 s first + last. Exact + L1: 8.25-8.4 s text (8.47-8.58 without E1), 9.14-9.33 s first + last. Gap left on the exact path 1.3-1.5 s.
- **measured** reference jobs over their twin: voice +1.33 s at 6 forwards, +0.86 s at 4; sheet +1.54 / +1.16 s; none under the 0.5 s line. /home/smarton/fasth3/data/flash-ref-overhead/ROWS-floor.md:100-124.
- **guess** what the owner was told (message of FastH3 task 1832, 21:03 PST 12-13; `ttp task FastH3 show 1832`, FL:245): exact work ends at 9.3-9.5 s on text and 10.2-10.5 s on first + last; no exact path reaches 8.0 s; text gets to about 8.0 s only with both picture-changing levers, first + last stays at 8.7 s or more. For text the coordinator's figure was about 8.3-8.6 s: the record has that only as exact + L1 (8.25-8.4, or 8.47-8.58 without E1). "No path reaches 8.0 s, not even at every ceiling": FL:72. The clock is held by the 160 W limit (row P1).
- **not found** the figure "8.3-8.6 s" in FastH3's records (searched FL, the t18xx task folders, the 4-step data folders).

## e. Cuts ruled out and why

Roots: D = /home/smarton/fasth3/data, P = /home/smarton/fasth3/private, T = /home/smarton/fasth3/tt-metal/tt-project, FL = P/best-timings/FLASH-LEFT.md, TB = P/best-timings/TABLE.md.
- **measured** two-thirds first forward on first + last (4 steps, 9.37 s against 10.51): seed 42 swims. Sign text / leaves flicker 19.1x / 9.7x the twin, over Console; framing drifts 2-5 px; with the drift taken out the still sign's letter edges change 2.64 against 1.50 grey levels (1.76x). Seeds 43, 44 hold. Clips of FastH3 task 1815 (job t1815a1-024749, yyz2-d30u08, commit 5d358a126b6f), read by FastH3 task 1839. D/flash-4step-twothirds/rows.txt:52, 165-170; FL:68. The landed key skips first + last and reference jobs (section d).
- **measured** skipping the max pass (0.49 s, FastH3 task 1811): no picture. Flat field on 6 of 6 clips; lowest frame PSNR 11.5-12.2 dB text, 13.2-13.7 dB first + last (bar 40 dB). FastH3 task 1840, broker job 005, yyz2-c21u08, 21:32 PST 12-13, seeds 42-44, tree 79d8c58b378a on build a29b7b89691c. D/flash-skipmax/rows.txt, verdict.json; T/t1840/NOTES.md:85; FL:83.
- **measured** the author's sparse setting on all 6 forwards, tau 1.25 (the records never name "Parshwa"): text 9.35 / 9.38 / 9.56 s against 13.99 / 13.94 / 14.04; VBench imaging under stock on 3 of 3; first + last flicker 1.8-2.0x stock on sign text, 1.8-2.4x on leaves, over on 3 of 3. FastH3 task 1736, yyz2-d35u02, 22:42 PST 12-12, seeds 42-44, commit a03c58046a92 on build 7521c0d87053. P/flash-sol/rows/TEXT-VERDICT-S-tau125.txt, FL-VERDICT-S-all-6.txt.
- **measured** the coordinator's figure "5.7-22 times stock" is on record for another arm: sparse on forwards 2-6, forward 1 dense, text with a still camera: still-area flicker x5.7 to x22 of stock's on 6 of 6 clips; first + last x2.2 to x4.4. FastH3 task 1762, yyz2-c21u08, tree 3dba04a274bc, 3 prompts x seeds 42, 43; job id not read. P/flash-still/TABLE.md:20.
- **measured** T2 on text (6 steps, sparse forwards 2-4; 11.52 s against 13.89): still-area flicker 0.99-2.21x stock, over 1.10x on 5 of 6 clips (task 1762, same box and tree). The serving project's served check (box f302, release 1d45d3d28cf8, seeds 42-44): text window up on 3 of 3; our measure on their clips 1.5-1.9x. Off for users since 17:07 PST 12-13. D/flash-t2-flicker/TABLE.md:7-36; TB:71; FL:64.
- **measured** sparse on top of 4 steps: forwards 2-3 8.23 s text / 9.13 s first + last, text flicker 3.8-5.3x of 6-step dense; forwards 2-4 7.46 / 8.47 s, 11.7-15.7x; first + last 10-15x; over Console. FastH3 task 1801, jobs t1801t1-001803 and t1801e1-002639, yyz2-c21u08, seeds 42-44, commit 46dfa072d6a5. FL:65-66; TB:72.
- **measured** two-thirds first forward stacked with LoFi on forwards 5-6 (6 steps, text): 12.07 s against 13.87; misses motion smoothness (-0.0019, seed 43) and background (ratio 1.15, seed 43). FastH3 task 1693, yyz2-d30u08, 12-10, commit d9649bb06011 on build a29b7b89691c; job id not read. TB:68, 33. LoFi on Flash is closed by order (FL:206).
- **measured** 2, 3 or 4 first forwards at half size with the upscaler (6 steps): 11.97 / 10.11 / 8.20 s against 14.96-15.04; background up to 1.38 of stock (bar 1.10), flicker missed; shelved. FastH3 task 1713, yyz2-c21u08, 12-12, commit ba296b215de6 on build f1d42f712847. D/t1713/RANKED.md:19-24, 93-96.
- **not found** HiFi4 attention on Flash: no row with job, box, seed or commit. The only line: "all HiFi4 with the accurate exp is slower (25.3 s a clip, task #1456)", P/flash-cuts/ATTN-CUTS-1683.txt:142 and FLASH-BEYOND.txt:222.

## f. Timing tables and set-up splits on record

Roots: D = /home/smarton/fasth3/data, P = /home/smarton/fasth3/private, T = /home/smarton/fasth3/tt-metal/tt-project, FL = P/best-timings/FLASH-LEFT.md. Files are on blx04; the box is where the jobs ran.
- **measured** D/t1713/RANKED.md (FastH3 task 1713, 23:26 PST 12-12): 28 ranked cuts toward 8.0 s at 6 forwards, the day's seconds (first + last as served 16.54 s at padded 79872, text 14.47 s), a stage reconcile. Per arm: D/t1713/arms/{l2,l3,l4,m2}/ROWS-<arm>.md. yyz2-c21u08, commit ba296b215de6 on build f1d42f712847. Some cited rows are estimates.
- **measured** T/t1736/NOTES.md:97-110 (FastH3 task 1736): text seconds per seed and per forward for stock, sparse on all 6, LoFi 3-6; stage split of seed 42. yyz2-d35u02, 22:42-23:03 PST 12-12, commit a03c58046a92 on build 7521c0d87053. Raw: D/flash-sol/rows1736.json, D/flash-sol/jobs/a.log, b.log.
- **measured** P/flash-sol/rows/FL-SWEEP-forwards.txt (task 1736): first + last seconds and picture lines for sparse forwards 3-6, 4-6, 5-6 at tau 1.25 and 1.0. Same box and commit.
- **measured** D/flash-sol/post/LINE-seconds.md (task 1736, 02:29 PST 12-13, records only): first + last 14.63-15.06 s at padded 77824 against 15.5-15.9 s at 79872 (steady forward 2.13 against 2.27 s). yyz2-d35u02; yyz2-d30u08 job t1738kpair21-080907, tree 94b7a8b198b3.
- **measured** D/flash-4step/rows/rows.txt (FastH3 task 1801): per clip the forwards, set-up, decode split and load for 6-step dense, T2, 4-step dense and 4-step sparse, both kinds. yyz2-c21u08, 16:18-16:27 PST 12-13, commit 46dfa072d6a5 on build a29b7b89691c. The two-thirds arm's table: D/flash-4step-twothirds/rows.txt (section c).
- **measured** T/t1844/rows.txt, results.jsonl, job-a.log (FastH3 task 1844): set-up before the first forward split by part, load and chip clock per clip. Broker job 006, yyz2-c21u08, 21:55 PST 12-13, tree 79d8c58b378a on build a29b7b89691c. Summary FL:253-293.
- **measured** tt-project/t1850/jobs/a.rows.txt at commit fe2fca32a947 (FastH3 task 1850; not in the checked-out tree, read with `git show fe2fca32a947:<path>`): tip against the change: set-up parts, load, clock; 7 clips byte-equal. Broker job 025, yyz2-c21u08, 23:10 PST 12-13, base 33060df8d39f.
- **measured** T/t1851/results.jsonl, table by T/t1851/rows1851.py (FastH3 task 1851): forwards a clip for served and three block-size arms. Broker job 032, yyz2-c21u08, 23:28 PST 12-13, tree 721c4cfd08d2 on build a29b7b89691c. Summary FL:309-333.
- **measured** D/flash-ref-overhead/ROWS-floor.md and 4f/ROWS-floor.md (FastH3 tasks 1809, 1842): voice and sheet jobs against the twin at 6 and 4 forwards; jobs/*.log hold load and chip clock per clip. yyz2-d30u08, 20:00 PST 12-13 to 00:01 PST 12-14, trees 4065f4f71152, 721c4cfd08d2, 56e843dbbcb0.
- **measured** streaming profiler: P/flash-cuts/ZONES-1637.txt (FastH3 task 1637): ms a forward by op, per chip, at 73,728 and 77,824 rows. yyz2-c21u08, 03:46-04:06 PST 12-09, tip e6b750851e27 on build a29b7b89691c; jobs 1637u1-114414, 1637t2-115417, 1637e2-120225.
- **measured** P/flash-cuts/FORWARD-GROUPS-1675.txt (FastH3 task 1675): op groups of one text forward, ours (f45ee407c95d) beside the author's branch (4bf18ea1f153). yyz2-d30u08, 16:15-16:41 PST 12-09.
- **measured** D/flash-kernel-cuts/SPLIT-1811.md, red.t1811c1.txt and .json, read0.txt (FastH3 task 1811): kernel zones inside the attention op, per chip; the profiler adds 57 ms a forward. yyz2-c21u08, 19:50 PST 12-13, commit 79d8c58b378a.
- **measured** FL:117-155: one forward by op group, from the profiles of tasks 1675 and 1811.

## g. On ltx-rt tonight (git log origin/ltx-rt, fetched 00:45 PST 12-14; commit times PST 12-13 unless a date is given)

Links: `https://github.com/tenstorrent/tt-metal/commit/<sha>`.

- **measured 00:50** bd5ff4ccf50eb7234ecdc47f401e9c4c3e2b77ae (on ltx-rt 00:31 PST 12-14; the tip). FastH3 task 1856:
  a new clip shape builds its RoPE tables once, not once per forward. One commit, 31 lines added and 2 removed in
  models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py (helper `_rope_tables`) and a 34-line test in
  test_prompt_reuse_minimax_h3.py. No new key. In the base pipeline file, outside the Flash files. Device check:
  yyz2-d30u08, broker job 066, 00:05-00:13 PST 12-14, tip and head in one process, host load 60-74, 1350 MHz: 9 of 9
  clip pairs byte-equal; the table calls on a changed clip 0.132 s before and 0.070 s after; the call between
  forwards 0.075 and 0.044 s. The whole gap between forwards did not resolve the saving at that host load (changed
  clip 0.809 s before, 0.882 s after; steady 0.708 and 0.732 s). The job stopped at its 500 s budget after 28 of 36
  clips. Notes: 8ac1bcd0f53e2395 to ltx-rt-mac before the push, 638467053194d2d9 to sulphur. Records: tt-project/t1856/.
- **measured** dc803793a692cd7a798dd01f82ce621a649d01b4 (23:35; on ltx-rt 23:43; the tip until 00:31 PST 12-14). Flash: a reference job
  with few pictures sends and projects 8192 condition rows, not the cap's 149632. FastH3 task 1842. Files:
  models/tt_dit/models/transformers/minimax_h3/transformer_minimax_h3.py, pipelines/minimax_h3/pipeline_minimax_h3.py,
  pipeline_minimax_h3_flash.py, tests test_flash_minimax_h3.py and test_trace_release_minimax_h3.py (119 lines added,
  8 removed). Device check: yyz2-d30u08, broker job 059, 10 s 1344x768, 6 forwards, 1350 MHz: set-up 0.19-0.20 to
  0.09-0.10 s, voice clip 16.01 to 15.98 s, sheet clip 16.28 to 16.19 s, 9 clips byte-equal. Records:
  /home/smarton/fasth3/data/flash-ref-overhead/, tt-project/t1842/.
- **measured** 6c3371f0f70ef86914da767fe1308e5be81759dc (23:23). Tests: the weight-load test reads the kept host
  tables themselves.
- **measured** 0030bbca542ebce88cea7efc2e1e9b1d5d66fa20 (23:23; on ltx-rt 23:30). A repeat of a shape uploads its
  kept host tables instead of rebuilding them (pipeline_minimax_h3.py, test_trace_release_minimax_h3.py,
  tests/unit/test_minimax_h3_shape_cache.py). FastH3 task 1850. Device check: yyz2-c21u08, broker job 025,
  23:10-23:16: first + last set-up 0.05-0.07 s shorter, 7 clips byte-equal.
- **measured** 33060df8d39f8fede4cff9af59fefdc0bf9360f1 (22:41), with 616ae9fff066f8534c36f7ef63d93fc6fab169fe
  (22:08) and 7bc2bd60a89583ca5392e8678c8da831b3485d5a (21:59): the two-thirds first forward key
  (`MINIMAX_H3_LOWRES_STEPS=1`, `MINIMAX_H3_LOWRES_SCALE=2/3`), text jobs of 4 forwards only, off by default. On
  ltx-rt since 23:22. FastH3 task 1847. Device checks: yyz2-c21u08 job 016 (22:46-22:49) and yyz2-d30u08 job 048
  (23:15-23:19): 8.59 s against 9.81 s at padded length 73728.
- **measured** 721c4cfd08d2d3ea8429aacf9b7876fbe5426654 (20:47): the 4-forward dense rule drops its warm-up check.
- **measured** a3d221d5324c930ca70d96cb47331f9097b49e96 (20:34): a reference job reads the block table's floor at
  its 10 s rung, padded length 79872.
- **measured** fd342a5f7f6847b8e89ba6dbdf02263f779f9a07 (20:30): a request of 4 forwards runs every forward dense.
- **measured** Also tonight, not on the Flash model path: 29d209623da1cefa1c723a570bbf041a816cbfd9,
  232250cdd29cbf23905d86a26fb348bb2b500962 (kept VAE rows for repeated keyframes),
  29a2f8f5d5cc404447369fb7e11b15302af1d2bf (a bad `MINIMAX_H3_FLASH_STEPS_JOB` is refused at warm-up),
  d57307c1cdd5bebbb87fc085b52738bb6a8d81a1, 38482fb60f57f73d82e2cc2693cd4bb20d725819.
- **measured 00:50** The serving pin file /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt names bd5ff4ccf50e since
  00:32 PST 12-14 (dc803793a692 from 00:01 to 00:32 PST) and lists the keys that stay off.
- **measured 00:50** Open, not pushed: FastH3 task 1846 (still queued at 00:44 PST 12-14, not begun, no branch) and
  task 1811's local branch (see Split). Task 1856 is landed (first line of this item).
- **guess** Open small exact cuts nobody has built: the attention mask kept across clips of one shape and the small
  text set-up rows under a content key (the two unbuilt pieces of FastH3 task 1850's change; 0.01-0.04 s a clip
  together, estimated); the per-clip set of the Sol route constants on a repeat of a shape. Not built, since speed
  changes on the Flash path wait for matched quality.
- **guess** The two-thirds first forward as the default for 4-step text waits for the owner's agent's look at
  served pairs.

## h. Trees, venvs, weights and caches of ours on yyz2-d30u08, yyz2-c21u08 and yyz2-d35u02

All lines **measured**, read only (`ls`, `du -x` under a timeout), 00:05-00:20 PST 12-14, unless marked. Lane = FastH3's
main folder on the box. Other projects' folders were not read. Nothing of ours is under /mnt/weka.

- How a job reads them (job.env): `TT_METAL_HOME=$B LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_KERNEL_PATH=$W
  PYTHONPATH=$W:$B/ttnn:$B/tools TT_METAL_CACHE=<lane>/cache/jit TT_DIT_CACHE_DIR=<lane>/cache/dit HF_HUB_OFFLINE=1
  PYTHONDONTWRITEBYTECODE=1`. B = a C++ build `<lane>/build-<key>`; W = a Python-only tree `tree-<sha>` of one ltx-rt
  commit (entries COMMIT, conftest.py, models, pytest.ini, tests, tt_py_test_utils_common).
- Build keys (`tt-project/harness/bin/fasth3-build --key <commit>` on blx04): 33060df8d39f, 6c3371f0f70e and
  dc803793a692 give 7521c0d87053. **measured 00:50** The new tip bd5ff4ccf50e gives the same key. A C++ build with that key exists on yyz2-d35u02 and on blx04
  (/home/smarton/fasth3/data/builds/7521c0d87053). On yyz2-d30u08 and yyz2-c21u08 the device jobs of tonight's commits
  ran their Python trees over `build-a29b7b89691c`.

### yyz2-d30u08 (/mnt/raid 21T, 19T free; host load 74.8 at 00:10 PST)
- Folders: /mnt/raid/smarton/fasth3-d30u08 (lane), fasth3-checks, fasth3-t1793, fasth3-t1841, fasth3-t1843.
- Builds in the lane: build-a29b7b89691c 2.7G (markers DONE-build-a29b7b89691c, DONE-check-a29b7b89691c),
  build-f1d42f712847 2.7G, build-d376121a6dc3 2.0G. Also venv, uv-cache 3.2G, hf-home.
- Trees: about 45 `tree-<sha>`, among them tree-dc803793a692 (COMMIT = dc803793a692cd7a798dd01f82ce621a649d01b4;
  tree-dc803793a692.changed.sha256 beside it, 8 lines) and tree-721c4cfd08d2 (tree-721c4cfd08d2.sha256, 14915 lines).
- Task folders in the lane: t1842 22G, t1847 1.7G (tree-33060df8d39f, job.env, job1847.sh, run1847.sh, drive1847.py,
  cases1847.json), t1809 14G, t1839 13G, t1783 24G, t1789 8.5G, t1815 4.9G. out 120G.
- Caches: cache 782G = cache/jit 40G (compiled kernels) + cache/dit 742G (device-form weights).
- Weights, models 341G: flash/fl2va_bf16 26G (six shards: 5365163944, 5068974528, 5341047744, 5344351120, 5302498352,
  1011854376 bytes); minimax-h3 196G; lightx2v-h3-turbo 6.5G (minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
  1383677808 bytes, sha256 97b775707bb5...; minimax_h3_hyperflow_8step_v1.0.safetensors 2795328008, sha256
  9297f4505bfd...; minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors and the 8step one, 1383677808 each);
  card/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix.safetensors 40222934056; v1/v1t.safetensors 40222982712;
  v1/v1tm025.safetensors 40222982784; erosmax/upscaler.safetensors 364309088; mystic-h3/MysticXXX_MMH3-V5.safetensors
  298932824.
- Flash reference weights: /mnt/raid/smarton/fasth3-t1793/flash/ref2va_bf16 (8 files, 27.9 GB; sha256 8 of 8 equal to
  the list of Hugging Face VideoRebirthAI/hyperflow-h3-flash at revision 6834923e1a9c; FastH3 task 1793).
- Device-form weights, cache/dit/minimax-h3/: transformer_resident_adaln_flash_fl2va_bf16_914cbb9c38f9,
  transformer_ref_resident_adaln_flash_ref2va_bf16_223c9f59da32,
  comfy_pruned_v1t_40222982712_resident_adaln, comfy_pruned_v1tm025_40222982784_resident_adaln,
  comfy_pruned_10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_40222934056_resident_adaln,
  transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0,
  transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0, the ref and fsdp-ref hyperflow 8-step
  entries, the ref2v turbo 4-step (e470d3043fb3) and 8-step (9bac880b1a5d) entries at x0.7 and x1.0, text_encoder,
  vision_tower, audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3, audio_encoder_split-weight_wp3,
  vae_decoder_t7_h16_w16_pxdenorm, three vae_encoder entries.
- **guess** v1tm025 is, by its name, v1t fused with Mystic at 0.25. Not checked against the serving project's rule.
- Checksum records: SHA256SUMS.small, SHA256SUMS.t1652, SHA256SUMS.t1652ab, in/SHA256SUMS.flash, in/SHA256SUMS.minimax-h3,
  in/SHA256SUMS.adapters (source weights and small files). **not found**: a SHA256SUMS of a build, of cache/jit or of
  cache/dit. Sizes per cache/dit entry were not read.

### yyz2-c21u08 (/mnt/raid 880G, 52G free, 95 % full; host load 33.7)
- Folders: /mnt/raid/smarton/fasth3-c21u08 (lane), fasth3-checks, fasth3-score, fasth3-t1735, fasth3-t1792.
- Builds: build-a29b7b89691c, build-ee42344e8464, build-f1d42f712847 (2.1G each). venv, uv-cache 3.3G. 11 trees.
  t1847 3.3G with tree-33060df8d39f and tree-616ae9fff066. No t1842 folder. out 9.4G.
- Caches: cache 237G = cache/jit 20G + cache/dit 214G + cache/jit_prof1637 3.0G.
- Weights, models 227G: flash/fl2va_bf16 26G; minimax-h3 196G; lightx2v-h3-turbo 5.2G (fl2v turbo 4-step v1.2 and
  v1.3, hyperflow 8-step v1.0); upscaler/upscaler.safetensors 364309088. No card, erosmax, mystic or v1 files.
- cache/dit/minimax-h3: transformer_resident_adaln_flash_fl2va_bf16_914cbb9c38f9, the fl2v turbo v1.3 and hyperflow
  8-step entries, text_encoder, vision_tower, audio decoder, vae decoder, two vae encoders. No ErosMax and no
  Flash-reference device weights.
- Checksum records: SHA256SUMS.bin, SHA256SUMS.small, in/SHA256SUMS.*.

### yyz2-d35u02 (/mnt/raid 880G, 168G free; host load 4.5 at 00:16 PST)
- Folders: /mnt/raid/smarton/fasth3-d35u02 (lane), fasth3-t1792 1.5G, fasth3-t1841 28G, fasth3-t1825fold 1.3G.
- Build: build-7521c0d87053 2.8G (marker DONE-build): the only box build with the key of tonight's commits. Trees:
  tree-a03c58046a92, tree-b81e9c0ca24f only. venv, uv-cache 3.2G. out 14G.
- Caches: cache 49G (cache/jit; cache/dit/minimax-h3 with transformer_resident_adaln_flash_fl2va_bf16_914cbb9c38f9,
  audio decoder, audio encoder, vae decoder, one vae encoder, vision_tower).
- Weights, models 303G: flash 26G (fl2va_bf16 only), lightx2v-h3-turbo 5.2G, minimax-h3 196G, mystic-h3 286M,
  upscaler 348M, v1 75G. Markers DONE-base, DONE-flash, DONE-hyperflow8, DONE-lightx2v, DONE-lightx2v-ref2v,
  DONE-mystic, DONE-small, DONE-transformer, DONE-transformer-ref, DONE-upscaler, DONE-v1t, DONE-venv. SHA256SUMS.small.
- CPU renders of FastH3 tasks 1792 and 1841 run here (pids 1423027 and 1432159); stopped by SIGSTOP at 23:54:45 PST
  12-13 for the serving project's stream timing, to resume at its done note, 00:45 PST 12-14 at the latest. By the
  owner's order every new CPU render starts on yyz2-d26u08.

### blx04 (the project host)
- /home/smarton/fasth3/data (builds/, flash/fl2va_bf16 and flash/ref2va_bf16 with SHA256SUMS.ref2va_bf16,
  flash-authors-ref/, flash-drift/, flash-voice-authors/, flash-ref-overhead/), /home/smarton/fasth3/private
  (flash-handover/, flash-ref-weights/, flash-still/, flash-cuts/, best-timings/, serve/).

## i. How we submit device jobs

- **measured** By the owner's message 5651 ("No direct device job, no private lock.") yyz2-d35u02 (since 17:26 PST
  12-13), yyz2-c21u08 (21:20) and yyz2-d30u08 (21:22) take device jobs only through the box's broker. No project
  resets a box. Under the agreed split ltx-rt-mac names the job in its design note and FastH3 submits it.
- Submit, from blx04: `ssh -o BatchMode=yes <alias> "cd <q>/cwd && tt-device-mcp run-bg -w <q>/cwd -e <q>/job.env
  -t 600 --preemptable '<command>'"`, with q = `<lane>/t<task>`. Status: `tt-device-mcp status -j <ID>`. Log:
  `tt-device-mcp logs -j <ID>`.
- Limits: `-t` at most 600 s; preemptable; the job ends cleanly on SIGTERM and resumes from a checkpoint; both arms of
  an A/B in one job on one box; a job that needs more time is split (one arm or config per job).
- **measured** The broker runs the command under `set -e`. After a job that does not end with exit 0 it resets the mesh
  and holds the box about 4 minutes (yyz2-d30u08, 21:56 PST 12-13: FastH3 task 1833's job 008 ended 75 after 5.8 s;
  again at 22:42 PST, job 028). So the command maps its own stop codes to 0 and writes the true code to a file:
  `'c=0; <command> || c=$?; echo $c > <q>/rc/<tag>; case $c in 7|75) exit 0 ;; esac; exit $c'`.
- FastH3's kit on blx04: `tt-project/harness/templates/broker-box/send.sh` (`submit <box> <task> <tag> <budget s,
  60..570> -- <command>`, `probe`, `collect <box> <task> <tag> <what>`, `run`) with `job.sh` beside it. Before a
  submit: `ttp occupancy <alias> --step test` and `tt-project/harness/templates/device-lint.sh <alias> --timeout S
  <task> <command>`.
- Which box: `python3 /home/smarton/tt-buddy-work/tt-project/harness/bin/beanfield-pick` (printed yyz2-c21u08 at
  00:05 PST 12-14). One first box per task.
- After each job: a box-hours row (`bin/fasth3-box-hours add <box> <task> <seconds> <what>`). Each timed job writes
  the chip clock (AICLK; 1350 MHz on these boxes) and the 1-minute host load beside its seconds.
- Flash keys of a job: `MINIMAX_H3_FLASH_PATH=<folder that holds fl2va_bf16 and ref2va_bf16>`; forwards per job
  `MINIMAX_H3_FLASH_STEPS_JOB` (4, 6 or 8); reference jobs run task ref2va (lowest ltx-rt commit that loads
  ref2va_bf16: 4edcce3a91f9); the two-thirds first forward `MINIMAX_H3_LOWRES_STEPS=1` with
  `MINIMAX_H3_LOWRES_SCALE=2/3` (text jobs of 4 forwards only, off by default). Padded lengths at 10 s 1344x768:
  text 73728, first + last 77824, reference 79872.
- No credential, token or key is part of this route beyond the ssh access FastH3 already has from blx04.

## j. FastH3's own records on the hedgehog start-picture case with Flash

The hedgehog case is `ex4` (long prompt) or `ex4s` (short prompt). P = `/home/smarton/fasth3/private`.

- **measured** Start picture only, against the authors' fp32 on CPU (FastH3 task 1517; /home/smarton/fasth3/tt-metal/tt-project/t1517/NOTES.md:104-105, :141-144). Clip ex4s, 107 frames, 6 forwards, seed 42. Ours: blx04, broker job 141, head 10155687b2b4. Velocity cosine by forward 0.9942 0.9839 0.9798 0.9762 0.9671 0.9461; relative error 10.9 18.1 20.2 21.8 25.5 32.6 %. Authors' bf16 forward against their fp32: 4.13 %; ours against that bf16 forward: 10.92 %. Rows: /home/smarton/fasth3/data/t1517/rows/dev-vs-ref.txt.
- **measured** Start picture only, 15 s (362 frames), 6 forwards, seeds 44, 42, 43 (FastH3 task 1642; P/flash/kf15-1c-vs-author/TABLE.txt:3-22). Ours (arm 1c): yyz2-c21u08, job t1573-1c-2-100049, tree 0d5718737a0f. Other side: the author's device branch pshah/hyperflow-flash at 4bf18ea1f153 on blx04 (jobs 466, 468), not the CPU reference. Sign-text flicker 0.565 against 0.528 (1.07 times); leaves 0.805 against 0.600.
- **measured** First + last pictures, 10 s (243 frames), 6 forwards, seeds 42, 43, 44 (FastH3 task 1736; yyz2-d35u02, tip a03c58046a92; P/flash-still/TABLE.md:125-158, P/flash-still/rows/fl-table.txt:22-36). Dense clips: 14.93 / 14.63 / 15.06 s. Flicker at crf 23, sign text and leaves: dense 0.07, 0.05 / 0.07, 0.12 / 0.07, 0.10; forwards 2-6 sparse 0.16, 0.22 / 0.21, 0.27 / 0.16, 0.22 (2.2 to 4.4 times dense). TT Console LightX2V, same request: 0.15-0.18 and 0.14-0.17. Clips on the box: /mnt/raid/smarton/fasth3-d35u02/out/fl1736-stock/; records /home/smarton/fasth3/data/flash-sol/out/fl1736-stock/.
- **measured** Same case, seed 42, on yyz2-c21u08 (P/flash-still/TABLE.md:297-311): dense 14.81 s, flicker 0.05 and 0.04; sparse on forward 2 only 14.13 s with the same flicker; forwards 2-6 sparse 11.47 s, 0.13 and 0.19.
- **measured** First + last, 4 forwards against 6, seeds 44, 42, 43 (FastH3 task 1624; P/flash-cuts/t1616-author/TABLE.txt:3-16). Ours: tree ba296b215de6 on yyz2-c21u08. Author's device branch: blx04 jobs 632, 644, 654. Sign-text flicker, 4 / 6 forwards, mean: ours 0.201 / 0.166, author 0.203 / 0.161. Still-area pulse at 4 forwards: ours 2.86 times its 6-forward clip, author 2.23 times.
- **measured** Start-picture clips with no flicker row read here: /home/smarton/fasth3/data/t1623/clips/flasho10/flasho10-ex4s-n243-f6-a-s42.mp4 (also s43, s45); notes in P/flash-camera/t1623/README.txt.
- **not found 00:50** Hedgehog rows against the authors' CPU output at first + last (FastH3 task 1792): none at 00:47 PST 12-14, 4-step or 6-step. Our dumps exist (job t1792fl-1214004310, 6 forwards, seed 42, noise-fl-s42, yyz2-c21u08, tree 46dfa072d6a5).
- **measured 00:50** Where the authors' two renders stand (T/t1792/NOTES.md, notes at 00:39 PST). 4 steps (ref-fl-s42-f4, CPU of yyz2-d35u02): its 4 forwards and final latents are on disk since 23:51 PST 12-13; the render has been held in its decode since 23:54:45 PST for the serving project's work on that box; the coordinator resumes it at the serving project's done note or at 01:20 PST. 6 steps in fp32 (ref-fl-s42, CPU of yyz2-c21u08): started 00:18 PST 12-14, 29-35 min a forward.
- **guess 00:50** Those rows, files under ROWS: 4-step latent and velocity rows 01:20-01:35 PST (fl4-early-forwards.txt, written by a detached script once the render runs again; it gives up at 03:00 PST); 4-step clip and flicker rows 02:15-02:30 PST (fl4-forwards.txt, bf16-flicker/fl4-lossless.txt, fl4-one-enc.txt, fl4-crf23.txt); 6 steps 04:15-04:30 PST.
- **not found 00:50** A TT Console clip of this first + last scene to set beside those flicker rows (T/t1792/NOTES.md). The Console rows of task 1736 above are from that task's own request.
- **not found** A hedgehog clip with a voice reference. FastH3's voice clips (tasks 1808, 1841) use a speaker's picture (/home/smarton/fasth3/tt-metal/tt-project/t1808/NOTES.md:32). Looked in: tt-project t1517, t1713, t1736, t1792, t1808, t1841 and P/flash*.

## First + last with a voice reference: what exists and what is missing

- **measured** Exists, FastH3 task 1793 (the Flash reference cells job of 12-13): yyz2-d30u08, tree b5fe2096ada7 over
  build a29b7b89691c, 10 s 1344x768 (243 frames), 6 forwards, seeds 42-44, cell and twin from the same noise
  (`noise.json` in each folder). Cell: ref2va_bf16 weights, task ref2va, start + last pictures, H3_SOL_ATTN=0,
  MINIMAX_H3_LOWRES_STEPS=0. Twin: fl2va_bf16, first + last, no reference. Job t1793-voice-1 (17:00 PST 12-13, exit 0,
  365 s): voice likeness (ECAPA cosine; held = at least 0.68 and above the twin) cell / twin 0.614 / 0.130 (seed 42),
  0.589 / -0.081 (43), 0.508 / 0.042 (44): held 0 of 3. Cell sound -12.3 / -10.6 / -12.4 LUFS with peaks at full
  scale; the reference voice is -18.0 LUFS. Record /home/smarton/fasth3/private/flash-ref-weights/ROWS.md; clips
  voice/ (cell-s42.wav, cell-s43.wav, cell-s44.wav) and pics/ (pair-s42.mp4, pair-s43.mp4, pair-s44.mp4, rows.md,
  sheet.png); rule tt-project/t1793/RULE.txt. The start picture is a speaker's, not the hedgehog.
- **measured** This route is our anchored extension. The authors' code at dc67ea77 rejects endpoints together with
  references (ltx-rt-mac's note a5aac2ab6e9c1380), so it has no authors' arm. Label it apart from native ref2va.
- **measured** Seconds with a reference: FastH3 task 1809 job j7 and task 1842 (items c and g).
- Controls, labelled apart:
  - **measured** Plain picture + voice (native ref2va, no endpoints): FastH3 task 1841. Arm A = the authors' full run;
    arm B = the authors' code at our picture size, forward 1 (yyz2-d30u08); same noise as task 1808's
    clips. /home/smarton/fasth3/data/flash-voice-authors/ (noise-voice-s42, text-voice-s42, text-voice-s42-e768,
    bin4.sha256); on the boxes /mnt/raid/smarton/fasth3-t1841 (compare script cmp/cmp1841.py). Not finished (item b).
    **measured 00:50** Arm A is now on yyz2-d26u08 (/home/smarton/fasth3-t1841), not yyz2-d35u02, and not started;
    arm B is at block 20 of 50 of forward 1. No compare row yet (item b).
  - **measured** Text only: FastH3 task 1792 (item a): /home/smarton/fasth3/data/flash-authors-ref/ noise-text-s42,
    dev-text-s42 and dev-text4-s42 (ours), ref-text-s42 and ref-text4-s42 (the authors'), rows/.
  - **measured** First + last without a reference (hedgehog): noise-fl-s42 and our 6-forward dumps (job
    t1792fl-1214004310, yyz2-c21u08, tree 46dfa072d6a5). The authors' render is not finished (item j).
    **measured 00:50** Still no row: the authors' 4-step render waits in its decode, their 6-step render runs since
    00:18 PST 12-14 (item j).
  - **measured** Per-block compare and block 0 inputs on the text clip: FastH3 task 1843,
    /home/smarton/fasth3/data/flash-drift/t1843/cmp/. Task 1843 sends its tables to ltx-rt-mac itself.
    **measured 00:50** Sent: the forward-1 per-block table (note c9c70816f1d40058) and the block 0 input table (note
    d8b917cb2f2d2131), both on thread a63c65cbf6b9ebc4 (item a).
- Missing list, as of 00:50 PST 12-14. FastH3 owns each. No job for them is promised here.
  - **not found 00:50** A hedgehog first + last clip with a voice reference. Task 1793's cells use a speaker's picture.
  - **not found 00:50** Same-noise forward-1 dumps and teacher-fed forward-2 dumps on this route. Task 1793's record
    on blx04 (/home/smarton/fasth3/private/flash-ref-weights/) holds clips and rows, no forward dumps; its folder on
    yyz2-d30u08 was not searched. No authors' side can exist for them: their CLI refuses a start or last picture
    together with references (cli.py:206-209, item b).
  - **not found 00:50** For this route, as a list: the ordered reference anchors, the resized picture and voice shapes
    and hashes, the effective text tokens, the clean and noisy condition hashes, the packed offsets, the time, RoPE
    and mask spans, the time rows and t/r per stream.
  - **measured 00:50** What is on record for the nearest control, plain picture + voice without endpoints (task 1841,
    item b), not for this route: the picture goes 1344x768 -> latent 48x84 -> 1008 reference rows in our port, and
    3584x2048 -> 128x224 -> 7168 rows in the authors' package; our device dump has rows video 1008 + 72576, audio
    510 + 810, 76001 tokens (broker job 022, yyz2-d30u08, seed 42, tree b5fe2096ada7); the authors never noise the
    reference sound rows, t == r == 1 (schedule.py:70).
  - **not found 00:50** The compare of that control against the authors' code (task 1841 arms A and B, item b): arm B
    about 03:20 PST, arm A about 09:45 PST 12-14 (**guess**).
  - **not found 00:50** The hedgehog first + last rows without a reference against the authors' render (task 1792,
    item j).

## Still to come (added here as results land; times PST 12-14 from the tasks' own notes, all **guess**)

Rewritten 00:50 PST 12-14. Arrived since the first version and now in the items above: ours against the authors' bf16
run and the flicker rows of three clips (task 1792, item a); the forward-1 per-block table and the block 0 input table
(task 1843, pointers in item a); the first bf16 bisect table (task 1859, item a); task 1851's rows (item d); task 1856
on ltx-rt (item g).

- FastH3 task 1792: hedgehog first + last rows against the authors' render. 4-step latent and velocity rows
  01:20-01:35; 4-step clip and flicker rows 02:15-02:30; 6-step rows 04:15-04:30 (item j).
- FastH3 task 1843: the forward-2 per-block table against the authors' fp32 01:00-01:10; the arm that feeds the
  authors' block input into our block 0 (broker job 074, sent 00:36); the six-forward bf16 control 02:15-02:40.
  Task 1843 sends them to ltx-rt-mac itself on thread a63c65cbf6b9ebc4.
- FastH3 task 1841: arm B's forward 1 and its compare about 03:20; arm A's start about 01:20, its full run about 09:45,
  sound and voice likeness after that.
- FastH3 task 1859: stopped by its stop rule after the first table. The norm split, the five groups together and the
  larger clip are staged, not begun; the full-size case has no arm. No time is set for them.
- FastH3 task 1846: still queued, not begun. Its first step reads task 1843's result and stops if the dense attention
  kernel is named as a port difference.
- FastH3 task 1851: done, nothing more to come.
- The missing items of the section above.
