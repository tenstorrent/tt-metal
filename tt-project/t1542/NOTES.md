# Task 1542: CPU reference of the authors' code with references + an anchored first frame (ex4, seed 44)

Question: is the darkening of base-H3 reference clips after frame 0 (and the 3-5 levels at frame 0) in the authors' code
too, or only in our tree? Pass line: "the authors' code falls the same" = within 2 levels at frames 0, 8 and 24.

Our device rows (task 1524, arm lxr-fl, tree bb3645e89ac9, 243 frames, 1344x768, seed 44; full-range levels under the
first picture): frame 0 -3.6, frame 8 -14.5, frame 24 -40.1, frame 120 -41.3, frame 242 -3.7.

## State (2026-12-08 17:30 EST, run 5847)

Done (read only, nothing launched, no box touched):
1. The authors' Diffusers pipeline has NO "references + anchored first frame" mode.
   `/home/smarton/fasth3/data/t1124/venv-ref/lib/python3.10/site-packages/diffusers/modular_pipelines/minimax_h3/modular_blocks_minimax_h3.py:103-110`:
   with `references` given the workflow is ref2va and `image`/`last_image` are ignored. The anchored reference
   (`MiniMaxH3Reference(image=..., anchor="first"|"last")`) is our tree's own recipe
   (`models/tt_dit/pipelines/minimax_h3/packing_ref2va.py`, `references.py:140-190`): the picture's condition rows take the
   target's grid at the clip's own first/last frame time and no slot on the shared rotary clock.
2. So step 1 is a hybrid: the authors' ref2va code (transformer_ref + LightX2V ref2v v1.0, their scheduler, text encoder,
   VAE; fp32 CPU; 243 frames; video shift 12, audio shift 3; 4 forwards) with both prepared pictures
   (`/home/smarton/fasth3/data/t1524/lxr-fl/anchor-first.png`, `anchor-last.png`, 1344x768) as image references, plus a
   patch of the position ids after the authors' layout step (`before_denoise.py:622-703`) that reproduces our anchored
   layout: anchored rows get the target frame grid, time `float(num_text_tokens)` (first) or origin + span - rescale
   (last), and the target audio/video rows are rebuilt from origin `float(num_text_tokens)` (the authors' code moved the
   clock by 1.0 per picture). Plain prompt (text after "Generated video:" of ex4/prompt.txt). Start noise of the device arm
   via `--noise-dir` (as `tt-project/t1438/ref1438.py:380-415`) if the shapes fit, else the authors' own seed 44.
   It answers: does our device run leave a float32 CPU run of the same recipe with the authors' model code.
3. Evidence already on record (task 1296): the authors' code with both ex4 pictures as PLAIN references (158 frames,
   seed 44, `/home/smarton/fasth3/data/t1296/ref/ex4-158-s44/frames/`) falls after frame 0 as well: mean luma 117.9 at
   frame 0 (pictures 125.05), 77.2 at frame 24, flat about 75 after. Rows by this task's measure: ROWS-1296.txt (to do).
4. Route: the Beanfield route was down at 17:20 EST (ssh to yyz2-d26u02, yyz2-d30u08, yyz2-c31u02: "route (bridge or
   tunnel) down"). Quad's rows: d26u02 free (task 1536's chain is ahead for it), d35u08 timing cells, d30u08 and c31u02
   busy; exabox no usable node; blx06 held. The render cannot start in this run.
5. Coordinator update 17:28 EST: on the CPU clip also report the framing (push-in to a close two-shot in frames 64-144?),
   a sheet of frames 0, 47, 120, 200, 242 beside our lxr-fl clip, PSNR of frames 47 and 120 against the nearer of the
   first/last pictures (ours 10.7 dB at frame 47), and name the clip's path in the hand-off (a new task uses it as its
   authors'-code arm for video shift 6).

Next step (exact):
a. `tt-project/t1542/off1296.py` through `tt-project/harness/bin/fasth3-cpu`: `off` rows at frames 0, 1, 2, 4, 8, 24, 120 of
   task 1296's 158-frame clip beside our lxr-fl rows -> ROWS-1296.txt.
b. `ref1542.py` (copy of `tt-project/t1296/ref1296.py` + noise dir + the layout patch), the noise export, the layout check
   against our tree's `packing_ref2va`, the box scripts (from `tt-project/t1536/bean/`), the read script (off rows, sheet,
   PSNR).
c. Hand off `waiting` on route up + a free host from the machine list; render under `/mnt/raid/smarton/fasth3-t1542`
   (ledger entry first, nice 19, at most 16 threads, off CPUs 0-3 and 32-35), about 15 h for 4 forwards.
