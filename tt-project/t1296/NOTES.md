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

## State at 23:21 PST 12-03 (run 4710)

- Tools, all in this folder: `ref1296.py` (runner: stages text / probe / run; torch's attention called on 2 heads at a
  time, since all 56 at once need 569 GB at 158 frames; saved forwards and block checkpoints, so a relaunch resumes;
  latent compare against job 574's stages after each forward; device-style export `cpu.mp4`), `ref1296.sh` (one stage
  through fasth3-cpu, memory floor, 36 h deadline, a progress note every 100 min), `chain1296.sh <probe|a|b|c> [threads]`,
  `feas1296.py` (sizes of the three forms from probe.json and text.json: writes
  `/home/smarton/fasth3/private/lx-ref-dark/cpu/FEASIBILITY.txt` and `/home/smarton/fasth3/data/t1296/decision.json`;
  exit 0 a form fits, 3 none fits, 4 the timing run needs a read: `decision-guard.txt` says why),
  `auto1296.sh <probe rc>` (waits for the timing run, runs feas1296.py, then the chosen form's chain),
  `post1296.py` / `post1296.sh` (the read: TABLE-CPU.txt, table-cpu.json, index.html in the cpu folder; the chain runs it
  at its end, and in form a also after the 158-frame clip).
- Jobs of run 4710 (`ttp detach`, CPU only): `probe1296` (text stage + the one timing run at 158 frames, started
  23:14 PST) and `auto1296` (waits for it, decides, runs the form). Log and rc files: `tt-project/state/runs/4710/`.
- Outputs: `/home/smarton/fasth3/data/t1296/ref/ex4-<frames>-s44/` (run.log, status.txt, progress.jsonl, start.json,
  latent-fwd<k>.json, record.json, cpu.mp4, lossless.yuv, DONE), `/home/smarton/fasth3/data/t1296/chain-start`,
  `notes.log`, `post.log`.
- Decision rule in feas1296.py: the largest of a, b, c whose projection is at most 36 h and 220 GB; 8 threads (inside
  CPUs 16-23) only when 4 does not fit that form or 8 saves a quarter of the wall. Form c's latent row is written when
  forward 1 of any form ends. Projection: block = linear parts + 28 groups of 2 heads; forward = 50 blocks; decode
  3.3 min per latent frame (39.9 min for 12 on record).
- Facts: fp32 runs sit at 128-129 GB resident after load; the text stage peaks at 187 GB; the order of message id 3033
  (task 1297) changes nothing here (coordinator, 23:15 PST).
- Next wake (when `auto1296` has ended): read `decision.json`, FEASIBILITY.txt, `auto1296.log`. Exit 0: the form ran:
  read TABLE-CPU.txt (if missing: `tt-project/harness/bin/fasth3-cpu tt-project/t1296/post1296.sh`), look at the
  frames in index.html, write the `sources:` and `model card:` lines and the hand-off (CR-V, CR-F, CR-R, CR-L, CR-P,
  CR-X first). Exit 3: no form fits: hand off done with the three sizes, cpu-run and read unrunnable. Exit 4 or 5: read
  `decision-guard.txt` or the probe's log, fix, relaunch (delete nothing but my own decision files). Exit 75: memory
  floor: relaunch `ttp detach auto1296 ...` (it resumes). Exit 76: the 36 h deadline: report what is on disk (latent
  rows), never restart past the cap.

## Forward-1 like-for-like check (run 4742, 06:35 PST 12-04; coordinator's steer of 06:15 PST)

Full lines: `/home/smarton/fasth3/private/lx-ref-dark/cpu/FWD1-CHECK.txt`. Numbers: `/home/smarton/fasth3/data/t1296/fwd1-check.json`
(logs `fwd1-check.log`, `fwd1-check-text.log` beside it). Tools: `chk1296.py`, `chk1296_text.py` (reads only).
- Same: start noise video and audio (max abs diff 0), the noise mixed into the picture rows (0), sigma of forward 1
  (video 1.0 to 0.97297, audio 1.0 to 0.9; model time 1 - sigma, pictures at 0.999), the Euler step (CPU factor
  0.027027, residual 9e-07; device state in bf16, worth about 0.06 rel L2), layout and row order (packing bit-equal on
  the noise), adapter fold by code (alpha / rank 0.0625).
- Different inputs: reference-picture latents rel L2 0.057, PCC 0.9984 (clean encode, device bf16 against CPU fp32);
  text conditioning: 2288 rows line up row for row, the 268 prompt-text rows agree (rel L2 0.015), the 2020 rows that
  carry the two pictures do not (rel L2 0.78; 0.18 without the 9 very large rows; 685 rows over 10%, 241 over 30%;
  very large rows at CPU 62, 82 against device 60, 135, 444, 1118). Device token tags are not saved.
- Stage: device st-fwd1 = state after the step; both sides turned into the x0 estimate: the same quantity. ref1296.py
  takes the device's before-state from the fp32 host rows (in-video), not the bf16 copy (dev0-video): 0.6663 becomes
  0.6638. No fix needed; nothing changed in the running job.
- So the DIFFERENT rows of forwards 1 to 4 are about the inputs, not placed on the transformer; RULE-CPU.txt has no row
  for this: word them as unexplained at the final read, and say the inputs differ.
- Split: video rows 0.664 / PCC 0.774, audio rows 0.214 / 0.977; latent frames 0-4 0.57, 5-8 0.78, 9-36 0.68, 37-46
  (past frame 124) 0.62: does not grow past frame 124.
- Named, not submitted: one blx04 job of job 574's clip with the CPU's text conditioning rows and picture encode put
  in. CPU block outputs of forward 1 are not on disk (block-ckpt.pt is one file, overwritten): a per-block twin needs
  one more CPU forward 1 after auto1296 ends (it can be fed the device's saved inputs: st-in-video, st-in-audio,
  st-prompt rows 0-2287 with the CPU tags). Not started.
- The reads ran as `FASTH3_CPU_THREADS=2 TTP_TASK_ID=1296-read tt-project/harness/bin/fasth3-cpu <venv-ref python> -I
  tt-project/t1296/chk1296.py` (own lock name: the task's fasth3-cpu lock is held by the running job).
- auto1296 untouched; at 06:27 PST it was in forward 3 of 4. The "Next wake" steps above still hold; add to the final
  read: the latent rows against the device compare runs whose inputs differ (this section).

## State at 19:30 PST 12-04 (run 4777): the 158-frame CPU clip is read, the 124-frame control still runs

- auto1296 chose form a at 8 threads (FEASIBILITY.txt: a 27.3 h, b 15.7 h, c 3.5 h at 8 threads; a 51.0 h at 4 threads is over
  the cap; each 187 GB). The 158-frame clip ended 13:31 PST 12-04 (exit 0), post1296.py wrote TABLE-CPU.txt, table-cpu.json,
  index.html and frames/. The 124-frame control started 13:42 PST; at 19:23 PST it was in forward 3 of 4, block 26 of 50.
  Expected end about 00:40 PST 12-05 (forwards about 23:15 PST, then decode and the read); the cap ends about 11:14 PST 12-05.
- Rows (crf-17 exports; L, H, C; the five frames): CPU 158: 84.0, 160.8, 11.3; 118.0 / 74.9 / 75.5 / 75.7 / 75.6; all-frames
  mean 78.8 (lossless frames: 83.9, 160.8, 11.3). Device job 574: 79.8, 170.8, 10.2; 76.6 / 81.4 / 80.0 / 80.4 / 80.5. Job 477:
  78.7, 168.0, 9.9. Device 124 frames (job 561): 110.2, 193.8, 17.2; 114.8 / 115.4 / 110.3 / 106.8 / 103.6.
- By RULE-CPU.txt (sha256 unchanged, checked): the 158-frame CPU clip is DIM TOO (L inside 71.8-87.8), highlights and colour
  down. The rule reads length only once the 124-frame CPU control is at 103 or more: not yet run to its end.
- Outside the rule (observation; `curve1296.py` writes CURVE-CPU.txt and curve-cpu.json in the cpu folder, every frame's mean
  luma): the CPU clip starts at 118.0 (the pictures: 125.05), is under 103 from frame 8, 89.7 at frame 16, 77.2 at frame 24 and
  flat at 74.6-75.8 from frame 32 to the end (frames 124-157: 75.5). The device clip of job 574 is 76.6 at frame 0 and 79.8-82.0
  after; job 477 the same shape. The device's 124-frame clip (job 561) goes 114.8 to 103.6, a slow fall, never under 103.
  So the settled level agrees (75.5 CPU, 80.4 device), but the CPU clip fades into it over about the first 24 frames while
  the device is there from frame 0, and the CPU's dim part covers frames 24-157, not only the frames past 124.
- Stills (an AI looked, no person): CPU frame 0 is bright and close to the first reference picture; frames 40-157 are a dark
  store scene. The scene differs from the device clip on the right side (CPU: a sign panel with garbled text; device: plant
  shelves), in line with the latent rows (forwards 1-4 DIFFERENT, PCC 0.773 / 0.766 / 0.787 / 0.796, rel L2 0.666 / 0.681 /
  0.648 / 0.634) and with the inputs that differ (section above). Thumbnail luma agrees with the table (trust the numbers).
- Card facts (copies saved 14:38 PST 12-03 under /home/smarton/fasth3/data/t1275/card-lightx2v-gh, -hf, -hf-api; pages
  https://github.com/ModelTC/Minimax-H3-Turbo and https://huggingface.co/lightx2v/Minimax-h3-Turbo):
  - README adapter table: the only Ref2VA row is "Ref2VA Turbo 4-step v0.1": 544p mixed aspect ratio, shift 12 / 3, 4 steps,
    4 NFE. No row for the v1.0 768p ref2v file we run: it is only in the HF file list (ref2v_turbo_4step_v1.0_768p_bf16, also
    8step v1.0 and v1.1 768p), commit "Release updated FL2V and REF2V BF16 and ComfyUI LoRAs" of 2026-10-20; no settings given.
  - Workflow file video_minimax_h3_ref2v_lightx2v_turbo.json: v0.1 ComfyUI adapter at strength 1, MiniMaxH3SigmaShift 12 / 3,
    BasicScheduler simple 4 steps, euler, three reference pictures, resize `match`, size from the selector at 16:9 and 1
    megapixel (1344x768; the README's workflow table says 960x544, 0.5 megapixel). Length: the reference node's stored value
    is 124, but its length input is linked to the formula max(5, round(a*24)) + (5 - ... % 17) % 17 fed by the "Float
    (Duration)" box, which holds 10: 243 frames. The ComfyUI guide (l.54-56): duration defaults to 5 s, 24 FPS, frames
    17n+5, so 5 s is 124 frames. Read from the file only; ComfyUI was not run. So "the workflow's 124 frames" is the guide's
    default, not a limit the card states; no card row or workflow gives 158 frames (158 = 17*9+5 is a valid count).
  - No second pass, upscaler or sparsity named for the Ref2VA adapter. No vendor claim on quality or speed is used here.
  - What we run beside it: v1.0 768p bf16 (Diffusers form) at strength 1, shifts 12 / 3, 4 forwards, Euler, 1344x768, 124 and
    158 frames, two reference pictures already 1344x768, our prompt, seed 44, official Diffusers pipeline on CPU in fp32.
    Differences and reasons: v1.0 768p, not v0.1 (it is the file serving runs; the card has no row for it); 158 frames (the
    length of the clip in question); Diffusers, not ComfyUI (the spec's authors' code); two pictures, not three (our case).
- Final wake (auto1296 ended): `cat tt-project/state/runs/4710/auto1296.rc`, tail of auto1296.log; exit codes as in "Next
  wake" above. Then: TABLE-CPU.txt's cpu124 rows and its control line; rerun curve1296.py (command in its header) for the
  cpu124 curve; look at cpu124-f*.jpg in frames/; write the hand-off `done` with CR-V, CR-F, CR-R, CR-L, CR-P, CR-X inside
  the first 1200 characters, `conclusion:`, cells rule, feasibility, cpu-run, read, `no_push`, `message` = the full answer.
  Wording by the rule: control at 103 or more and 158 DIM TOO: the authors' code dims at 158 frames too (the rule's row for
  that); control under 103: no reading about length, say both CPU clips are dim and that the rule stops there. Either way
  add the curve observation, the latent rows as unexplained with inputs that differ, one seed, one case, an AI looked.
  The blx04 job that would place the difference was named in run 4742's hand-off: do not file it again.

## Final read, 23:50 PST 12-04 to 00:10 PST 12-05 (run 4785): both CPU clips are in; the task ends `done`

- auto1296 ended rc 0 at 23:50 PST 12-04 (124-frame run ended 23:49:50, post step exit 0). Peak memory (VmHWM): 148.7 GB at
  158 frames, 144.3 GB at 124 (sized 187 GB, cap 220 GB); the chain ended inside the 36 h cap.
- RULE-CPU.txt sha256 checked again: a470396c...dfb21d, unchanged.
- Rows (crf-17 exports; L / H / C; lines 103 / 181 / 13.5): CPU 158: 84.0 / 160.8 / 11.3. Device 158 set like main (job 574):
  79.8 / 170.8 / 10.2; as served (job 477): 78.7 / 168.0 / 9.9. CPU 124: 110.3 / 192.6 / 16.8 (five frames 115.3, 115.3,
  110.8, 105.6, 104.6). Device 124 (job 561): 110.2 / 193.8 / 17.2.
- By the rule: 158-frame CPU clip DIM TOO, 'as dim as the device' (84.0 inside 71.8-87.8), highlights and colour down; the
  124-frame CPU control holds (110.3, line 103), so the reading about length stands: the authors' code is dim at 158
  frames as well; the dimming is not made by device code, it comes with the model and adapter at that length.
- Curve (CURVE-CPU.txt, rerun with cpu124; observation): CPU 124 goes 115.3 to 104.6, never under 103, the same slow
  fall as the device's 124-frame clip (114.8 to 103.6). CPU 158: 118.0 at frame 0, under 103 from frame 8, 77.2 at frame 24,
  flat 74.6-75.8 after. Device 158: 76.6 at frame 0, 79.8-82.0 after.
- Pairs (new tool `pair1296.py`, writes PAIR-CPU.txt; luma PCC on the five frames; observation): 124 frames CPU against
  device: frame 0 0.992, later 0.56-0.76. 158 frames CPU against device (job 574): frame 0 0.793 (mad 49: CPU bright,
  device dim), later 0.64-0.72. Device against device at 158 (jobs 477, 574): 0.89-0.97. So frame 0 agrees at 124 and not
  at 158; after frame 0 the CPU-device agreement is about the same at both lengths and under the device-device scale.
- Stills of cpu124 (an AI looked, no person): bright store scene, hedgehog left, rabbit centre, sign right, plant shelves;
  frame 62 has the same composition as the device's frame 62 (job 561).
- Correction to "Fixed facts": the reference venv's diffusers is 0.40.0 (record.json of both runs and the venv's
  metadata), not 0.36.0.dev0. ref1227.py's help line: the official pipeline takes 120 to 360 frames, so 158 is inside
  its range.
- Page: index.html now also has the five crf-17 clips (copies under cpu/clips/) and links to CURVE-CPU.txt, PAIR-CPU.txt,
  FWD1-CHECK.txt, added by hand after post1296.py: a rerun of post1296.py drops that block (marker `clips1296`).
- Housekeeping: both block-ckpt.pt (resume checkpoints, 1.1 G each) deleted; data folder 1.2 G. Ledger: machine change
  7318 (data folder, ends 12-12) and 7319 (result folder, kept, ends 12-19). Machine change 6475 already read 12-10.
- Open (named in the hand-off, no follow-up filed: the coordinator's go decision allows none that needs a device job):
  why frame 0 is bright on CPU and dim on the device at 158 frames; the latent rows DIFFERENT with inputs that differ;
  other seeds and cases.
