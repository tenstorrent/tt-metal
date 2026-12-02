# Task 1136 notes (darkening from frame 0)

State at 02:30 PST 2026-12-02:
- Steps 1, 2a, 2b (448x256), 2c (CPU part), 3 done: files in /home/smarton/fasth3/private/darkening/ (RULE.txt, step1-fits.txt,
  step1-main-align.txt, stage-a.txt, stage-b.txt, authors-lx.txt). Each was sent with ttp notify (queued until the run ends).
- Finding so far: main and ltx-rt both keep gain (0.86) and lose an even 2 stored levels on frame 0; main's "gain loss" was the
  fit's crop (stretch against cover crop). The authors' code loses about the same (their VAE alone about half).
- Device jobs (blx04 broker, 600 s, preemptable, ltx-rt e1d48ddcc360 default path, seed 44, hedgehog start frame, 10 s):
  chain c1136lx -> job 132 (LightX2V), chain c1136hf -> job 133 (HyperFlow). At most 3 jobs for the task (CAP in chain1136.sh).
  Chain state: tt-project/t1136/c1136{lx,hf}.{state,log,results,ran,done} in the project root. Detach rc files:
  tt-project/state/runs/4123/c1136{lx,hf}.rc (run 4123).
  Outputs: /home/smarton/fasth3/data/t1136/out/{lx,hf}/: <label>-ex4s-10-f<N>-<arm>-s44.{json,yuv,rows.npy,enc.npy,start.png},
  capture.json and <name>.canvasNN.npy (decoder RGB of one device per mesh row, before the YUV step), setup.jsonl, renders.jsonl.
  Arms: a default; b = a's last frame as start picture (chained); c = start picture + 2 levels; d = c's last frame + 2 (chained);
  f (optional) = start picture + 3 levels.
- Next step once both chains are done (c1136lx.done and c1136hf.done exist):
  1. fits of frames 0, 8, 24, 120 for arm a (fit1136.py yuv), chained fits b against a's last frame, d against c's;
  2. stage f: device Y minus CPU BT.601 conversion of the canvas RGB (signed mean, by luma range);
  3. stage e: CPU decode (authors' VAE, t1124 venv-ref, python -I -B) of latent crops of <name>.rows.npy against canvas RGB;
  4. stage c device part: <name>.enc.npy against CPU-encoded rows; stage d: latent frame 0 of rows against enc rows;
  5. sheets, REPORT.txt, note for main, result.json. A port-side part found -> fix (step 4 of the spec); else proposal only.
- CPU tools: tt-project/t1136/fit1136.py, stage_a.py, stage_b.py (commits fbc2ba7d8075, e3cd322d167a, ee024efd9ee7).
