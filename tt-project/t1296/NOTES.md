# Task 1296 notes: CPU reference (authors' code) for the LightX2V two-reference clip of ex4, 124 and 158 frames

Read this file alone after a compact. Times are PST. No device job, no broker submit, nothing goes to ltx-rt.

## Fixed facts
- Rule: `/home/smarton/fasth3/private/lx-ref-dark/cpu/RULE-CPU.txt`, written 22:46 PST 12-03 before any run,
  sha256 `a470396ca1e8bf408062221ac8f34f09b5e0a554500fd7071f3345d0f3dfb21d`. Never rewrite it.
- The clip: base H3 transformer_ref + `/home/smarton/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors`
  (sha256 e470d3043fb3) at 1.0, Euler, 4 forwards (num_inference_steps 5), shifts 12 / 3, seed 44, 1344x768.
- Device twin: job 574 (`/home/smarton/fasth3/data/t1292/out/pin/pin-fp-d-s44.*`, read only), 158 frames, bit-equal
  to main. Its pictures: `/home/smarton/fasth3/data/t1275/frames/ex4-first.png` and `ex4-last.png` (1344x768).
  Its prompt: `/home/smarton/fasth3/data/t1124/ex4-prompt.txt` (1215 chars, sha256 f5588a0c87f7). Its sigmas:
  video 1.0, 0.97297, 0.92308, 0.8, 0.0; audio 1.0, 0.9, 0.75, 0.5, 0.0. Rows: 2016 picture + 47376 video + 526
  audio; device text rows 2288 (sequence 52206). Stage saves: st-noise-{condition,video,audio}.npy, st-enc-video.npy,
  st-in-{video,audio}.npy, st-fwd1..4-{video,audio}.npy, st-prompt.npy.
- Device rows (TABLE-BRACKET.txt): 158 frames seed 44 level 78.7 (job 477) / 79.8 (job 574), 95th pct 168.0 / 170.8,
  colour 9.9 / 10.2; 124 frames seed 44 (job 561) 110.2, 193.8, 17.2. Line 103.
- Authors' code: `/home/smarton/fasth3/data/t1124/venv-ref` (read only), diffusers 0.36.0.dev0, torch 2.14.0+cpu.
  Template: `tt-project/t1227/ref1227.py` arm `plain` (workflow ref2va, MiniMaxH3ImageReference, text stage split off).
- Records of CPU cost (fp32, 4 threads, CPUs 16-23): ref2va 448x256 x 124 (4368 rows): forwards 1145-1634 s;
  fl2va 1344x768 x 39 (14112 rows): forwards 68-75 min, decode 39.9 min, VmHWM 132.6 GB after load, 140.0 GB at end.
- Official text rows at 448x256 were 496 (device 4096 padded): the official sequence at 158 frames is about 50.4k.

## Cap
36 h of wall and 220 GB. Forms: (a) 124 + 158 with decode, (b) 158 with decode, (c) forward 1 at 158, latent compare.

## State
- 22:46 PST 12-03: folders made, rule written. Next: the runner `tt-project/t1296/ref1296.py`, the conditioning,
  the one timing run (one transformer block at 158 frames), then `FEASIBILITY.txt`.
