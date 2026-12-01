# t1094 notes: the 10Eros-Max card's two-pass recipe (look-only, no_push)

Written by run 3953, 04:43 PST 12-01. About $40 of the $50 budget was spent by then: a wake must be short.
Read this file and the status files, then act; do not re-derive. No subagents.

## Done cells
fetch, sigmas, enhancer-read: /home/smarton/fasth3/private/fine-noise/two-pass/ SIGMAS.txt, ENHANCER.txt,
RULE.txt (written 03:30 PST before any clip; never rewritten, only dated lines appended).
(My 03:46 PST progress note carried a wrong stamp, "03:58 PST".)

## Recipe, checked against the workflow file and ComfyUI 3b917711
- pass 1: lcm, 8 forwards, simple schedule, shifts 12 / 3, no CFG (= our default 8-forward schedule).
  arm 2p-046: 896x512 (latent 32x56). arm 2p-030: 736x416 (latent 26x46). 10 s = 243 frames, 72 latent frames.
- learned 2D latent upscaler on the host (upscale1094.py) to latent 48x84 (1344x768): 1.5x for 046;
  1.846 high and 1.826 wide for 030 (the node resizes to the target size, not by a whole factor).
- pass 2: 3 lcm forwards, linear_quadratic at denoise 0.3: video sigmas 0.813, 0.618, 0.347, 0; audio
  0.520820, 0.287978, 0.117269, 0. Start = 0.813 noise + 0.187 upscaled latent. The sound is pass 1's.
- control: one pass, 8 Euler forwards, 1344x768, same seed. Every row: dense attention (no Sol).
- Differences from the workflow, to state in TABLE.txt: its BlockSparseAttention runs only on CUDA and its own
  note says bypassing it is better on ErosMax v1, so dense; our Sol is a different scheme, so a Sol first pass
  is not an arm. The 3D-conv upscaler file does not load without new code: not an arm. Start image: the
  pipeline's own start-frame job at each pass's size. Noise draw order is diffusers', no bit parity with
  ComfyUI. No RTX Video Super Resolution 1.3x and no film grain 0.005 after the decode.
- task #1037 already ran this recipe on the Turbo file on 11-30 (896x512 to 1344x768, dense, seeds 6, 15, 7,
  ultrafast crf 20): no gain (shimmer 0.138/0.146/0.123 against 0.133/0.136/0.133), 13.3-13.6 s a clip. The
  spec's "no task ran it" is wrong there. New here: Mystic 0.25, hedgehog and owl, start-frame jobs, the
  0.3 MP arm, Chili's clips beside, the crf 17 export.

## Running (both detached by run 3953; names chain1094 and cpu1094)
- chain1094.sh ad0eadcc6592...: at most 3 broker jobs of 600 s on blx04 (blx04-submit.sh, spec-all.txt,
  run1094.sh, drive_t1094.py). Lines: t1094/chain1094.results; it ends by writing t1094/chain1094.done (rc).
  Job 1: first passes and controls. Job 2 once up-046 and up-030 of f-c4-s42 exist. Job 3 once every first
  pass is upscaled. Turbo (v1t, t-c4-s42, arm 046) only when Mystic has nothing left to run.
- cpu1094.sh under fasth3-cpu (holds the task's fasth3-cpu lock for its whole life, so nothing else of this
  task can start through fasth3-cpu while it lives): exports, upscales, `m1094.py auto`, the first-report
  note (`m1094.py first`, posted by the worker itself), `m1094.py fur` whenever measures/windows.json is new,
  and the fp32 reference (ref1094.sh: 4 s text clip of hedgehog seed 42, 736x416 first pass; paused while the
  other steps run; about a day). Status: t1094/cpu1094.status; output t1094/cpu1094.log; reference logs
  data/t1094/ref/{ref.log,encode.log,p1.log}; `ref/failed` = it ended without a clip; `touch ref/off` keeps a
  restarted worker from starting it. t1094/measures.settled = chain ended and nothing left to measure.
  The worker ends only after the chain and the reference. Stop it only by its pid (TERM; it stops the reference).

## Names
- /home/smarton/fasth3/data/t1094/out/ad0eadcc6592-<v1tm025|v1t>/: p1-<arm>-<key>.safetensors,
  up-<arm>-<key>.safetensors, 2p-<arm>-<key>.ok, ctl-<key>.ok, results.jsonl (kept clips: step_s,
  to_denoise_s, render_s, sections_s, decode_profile, not_steady, sigmas), renders.jsonl, setup.jsonl.
  key = <f|t>-c<4|1>-s<seed>: f start-frame, t text; case 4 hedgehog, 1 owl.
- exports/<file>-<name>.mp4 (x264 veryfast crf 17, no sharpen, from the crc-checked .qp0.mp4), index.jsonl.
- measures/: measures.jsonl (shimmer_p90 whole frame, window_shimmer_p90 in the hedgehog window 160,0 512x256),
  stills/<id>.jpg (frames 0, 100, 242 with a 128 px grid), pairs/<id>.mp4 (control left), bg/<id>.jsonl
  (bgstab: cam_px, ratio_own, static_frac), fur.jsonl after windows.json. ids: v1tm025-2p-046-f-c4-s42,
  v1tm025-ctl-f-c4-s42, chili-ex4-i2v, chili-ex4-t2v, chili-ex1-*, chili-cals4-*.

## The wake (measures.settled, or 14:00 PST at the latest)
1. tail t1094/chain1094.results and cpu1094.status; count rows in measures.jsonl. A failed job: quote its last
   20 log lines and first error line (out/<...>/batch/run.last.log) before naming a cause.
2. Look at the stills (Read each jpg) of every hedgehog and owl clip and of Chili's; write
   data/t1094/measures/windows.json {id: [x, y]} (128x128 on fur, from frame 100, checked on frames 0 and 242)
   BEFORE any fur number is read. The worker then runs `m1094.py fur` within a minute (if the worker has ended:
   `tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t1094/m1094.py fur`).
3. TABLE.txt in the private folder by RULE.txt: per row recipe, sizes, sigma lists, attention mode,
   shimmer_p90, window shimmer, fur band (window and whole frame), background numbers, times, clip and pair
   paths. Required lines: export, verdict, background, sources, model card (card beside ours), reconcile
   (per-forward x forwards + stages = clip; residue named; steady clips only), gap (clip time against one
   box's real-time line of about 9.3 s and the 3.7 s target; each open cut; the gap left), open condition
   (the user's look at the pairs; a passing arm is a proposal; no default changes), "looks by AI on stills".
   Check with ffprobe that Chili's clips are 1344x768 before setting them beside ours; say their encode.
4. Copy clips and pairs to the private folder (clips/, pairs/), write index.html, then
   `ttp obligation receipt o364 "<TABLE.txt path>"`, a `ttp note` per finished cell, result.json with the full
   answer in `message`. Cells left: ref-0.3mp (4 s text reference; report its state and rate),
   ref-0.46mp (not run: one reference clip takes about a day on 4 threads), dev-0.3mp, dev-0.46mp, timing.
5. Rows without a clip are "not run". No further sweep without a new go. Leave the rank line
   `"1094": 2` in harness/bin/fasth3-blx04-ranks.json until the device jobs have ended, then remove it.

## Run 3970 (05:15-05:30 PST 12-01): job 887 failed on our own guard, fixed, chain relaunched
- blx04 broker job 887 (chain step all.1) ended failed, exit 6, after 109 s: no first pass, no clip. First error
  line of data/t1094/out/ad0eadcc6592-v1tm025/batch/run.last.log (line 370):
  `E AssertionError: Sol attention is requested: these rows are dense`, raised by drive_t1094.py's own check
  `assert pipeline._requested_sol_schedule() is None` (it got SolSchedule(tau=1.13, dense_steps=3, ...)).
  Cause: run1094.sh only unset the H3_SOL_* switches, and the v1tm025 and v1t files run Sol by default when
  H3_SOL_ATTN is unset (policy.SOL_DEFAULT_ON). The devices closed cleanly; nothing else was wrong.
- Fix: run1094.sh exports H3_SOL_ATTN=0 (the off switch: every forward on the dense ring path); the driver
  now requires exactly {"H3_SOL_ATTN": "0"} and labels rows "dense ring (H3_SOL_ATTN=0)".
  For TABLE.txt: serving's "dense" is H3_SOL_ATTN=1 with H3_SOL_DENSE_JOB=1 per request (Sol build, dense
  job); ours is Sol off. Both run every forward dense; say which one the rows used.
- chain1094.sh now starts after the steps already ended in chain1094.state (chainlib adopts an ended step and
  would have returned job 887's failure again). Relaunched 05:20 PST as step all.2 (detached from run 3970,
  pid 292927). chain1094.ran holds 887, so at most 2 more jobs (3 in all, 30 box-minutes; 2 used so far).
- measures.settled of 05:14 PST was removed after the relaunch (it meant "chain ended, nothing to measure").
  The CPU worker (pid 2747669) and the reference (group 2747696) kept running through it.
- Expected: the next job runs first passes and controls (hedgehog rows first) and likely stops on its clock
  (exit 7, resumable); the last job waits for every host upscale, then runs the second passes. Rows not
  reached (likely owl rows and the Turbo arm) are "not run"; task #1037 ran this recipe on the Turbo file on
  11-30 (no gain: shimmer 0.138/0.146/0.123 against 0.133/0.136/0.133, 13.3-13.6 s a clip): say so in TABLE.txt.

## Corrections (run 3953)
- My note and o364 progress line of about 04:40 PST 12-01 said the CPU worker and the reference had started and
  the drivers were committed. Then only the chain ran and only RULE.txt was committed. The worker and the
  reference started at 04:43 PST; all scripts were committed right after. A correcting note went out.
- Device job 1 of the chain is blx04 broker job 887 (submitted 04:41 PST).

## Run 3974 (05:50-06:30 PST 12-01): new order (message id 2138 and the 06:07 PST update), job 894, new gates
- Case order: alley start + last frame seed 6 (key fl-ca-s6) first, then hedgehog seed 42 (fl-c4-s42), then ex1,
  the grocery store with a car (fl-c1-s42: our case 1 seed 42, the frames of tasks 1066/1082/1086; our prompt
  differs from Chili's ex1 job only in the camera sentence). Hedgehog 43, the owl text rows, Turbo: left out
  (say so in the table). Names now: kind `fl` (start + last frame); modes p1, 2p, ctl (8 dense Euler forwards),
  d4 (4 dense forwards = dddd), 2s (trilinear path check: never exported, opened or measured).
- AMENDMENT.txt (06:07 PST, beside RULE.txt and here; before any two-pass clip): controls are task 1066's 8-dense
  anchor and task 1086's dddd clip in task 1086's crf 17 export
  (/home/smarton/fasth3/private/streaming/shimmer-dense/clips/); "clearly steadier" = at or under 0.85x the
  anchor on the whole frame and in the window; "worse" = over 1.10x on either; else "not clearly steadier".
  Windows at 1344x768: alley 864,64 320x384; hedgehog 160,0 512x256; ex1: data/t1094/measures/shimmer-windows.json
  {"c1": [x, y, w, h]}, placed on a still of an ex1 control (stills/<id>.f100.jpg, 64 px grid) before any ex1 clip
  is measured (m1094.py skips ex1 clips until the file exists).
- Job 894 (chain step all.2, 470 s, completed): all 6 first passes, the 2s path check, and both ex1 controls
  (ctl-fl-c1-s42, d4-fl-c1-s42: ex1 had no crf 17 anchor or dddd clip on record). Jobs used: 887, 894.
- Detached by run 3974: worker `cpu1094b` (cpu1094.sh; rc state/runs/3974/cpu1094b.rc) and chain `chain1094`
  (rc state/runs/3974/chain1094.rc). Stop either only with `ttp detach --stop <name>`.
  Worker: upscales one at a time in the order 046 alley, 030 alley, 046 hedgehog, 046 ex1, 030 hedgehog, 030 ex1
  (about 9 min each; the upscaler file has no learned resize branch, so its network resizes its features
  bilinearly in the middle, as the node does with this file: the "回退插值" line in cpu1094.log is that).
  Exports and measures run only while t1094/measure.on exists (created 06:22 PST); they pause the upscale.
  Chain: job 3 (all.3) is submitted the moment an alley upscale exists and renders what is upscaled at its
  start, the alley first. Job 4 only if t1094/alley.verdict's first line starts "clearly steadier" (then after
  the remaining upscales); else the chain ends. At most 4 jobs, 600 s each, never 1200.
- m1094.py auto: stills of everything; shimmer of the alley controls, then the alley two-pass clips (046 first).
  The first alley two-pass clip measured writes alley.verdict and first.ready and returns; the worker posts the
  first-report note (`m1094.py first`: numbers, the AMENDMENT word, times, then first-look.txt if present and
  first-extra.txt) and calls auto again for the rest (other cases' controls and Chili's clips only once that
  case has a two-pass clip; `touch data/t1094/measures/all.on` and remove exports/.measured for everything).
  Pairs: measures/pairs/<id>.vs-anchor.mp4 and .vs-dddd.mp4 (control left). bgstab against the anchor.
- If the first alley clip is not clearly steadier: the note says so, the matrix is cut to clips already
  rendered, no further job (the chain enforces it). Then: look on stills, fur windows (windows.json), TABLE.txt.

## Run 3974, 06:40 PST 12-01: the 06:25 PST update (message id 2142) — read this before anything above about ex1
- Prompts confirmed (note 06:33 PST): every clip is sent only `CASES[case]["video_prompt"]` (clean prompt); the
  reused anchors (task 1066) and dddd clips (task 1086) were sent the same strings. Records now carry
  prompt_head / prompt_kind / prompt_sha256; the driver asserts no sheet text in any case.
- ex1 is now case `x` (key `fl-cx-s42`): chat-int's first.jpg, last.jpg and the text after 'Generated video:'
  (data/t1094/frames/ex1-chat-int, fitted frames in frames/<size>/cx-s42-f{0,242}.png). Flag `ex1x.on`.
  Our older case 1 (`fl-c1-s42`, job 894's clips) is left out everywhere: `ex1.on` removed, m1094.py skips
  its exports, `up-*-fl-c1-s42.safetensors.failed` markers keep the worker and the chain off it.
  Addendum: AMENDMENT-ex1.txt (here and beside AMENDMENT.txt). Window cx: x 768 y 384 576x320
  (measures/shimmer-windows.json, placed 06:39 PST).
- First report: NOT posted by the worker any more. `m1094.py auto` writes `alley.verdict` + `first.ready` at the
  first measured alley two-pass clip and then measures nothing else until `first.posted` exists. The wake:
  1. Read measures/stills/<alley 2p id>.mid5.jpg (and .jpg) for sheet content; write `first-look.txt`
     (one paragraph: look by AI on stills, what was seen, sheet content seen or not).
  2. `python_env/bin/python tt-project/t1094/m1094.py first` -> post with `ttp note`, then
     `ttp obligation progress o364 "<evidence>"`, then `touch tt-project/t1094/first.posted` (the worker then
     measures the rest). `first.noted` is the old worker's flag (touched so it never auto-posts).
  3. Not "clearly steadier" (alley.verdict line 1): the early word is that same note; no further job (the chain
     decides this by itself from alley.verdict).
- Controls' mid-clip frames looked at 06:39 PST (in first-extra.txt): no sheet content. Still to look at, before
  they enter a report: each two-pass clip and the ex1 controls (stills/<id>.mid5.jpg, made by `m1094.py auto`).
- Every report and TABLE.txt names each clip's prompt kind ("clean prompt" for all of ours).
- Worker restarted as detached `cpu1094c` (names cpu1094, cpu1094b, chain1094 are used up in run 3974).

## Run 3980, 07:15 PST 12-01: table written, worker stopped, task handed off done — read this first
- TABLE.txt is in /home/smarton/fasth3/private/fine-noise/two-pass/ (copy here: t1094/TABLE.txt), with clips/
  (our 5 exports), pairs/ (6 half-size from m1094.py, 6 full-size 2688x768 from pairs_full1094.sh) and index.html.
- Result: alley seed 6 two-pass 0.126 / 0.156 (896x512 first pass) and 0.142 / 0.158 (736x416) against the 8-dense
  anchor's 0.153 / 0.175: not clearly steadier by AMENDMENT.txt, so no job 4 (06:56 PST update: no further job).
  Hedgehog seed 42 two-pass (896x512) 0.011 / 0.008 against 0.023 / 0.023 (anchor) and Chili's 0.008 / 0.003.
  Fur band 0.56 against 0.55 (anchor), 0.57 (dddd), 0.58 (Chili). RULE verdict: MISS for both arms (S1 not met on
  seed 42, seed 43 not run). Device time 15.0 s (046) and 12.7 s (030) against 10.0 s dddd, plus the upscaler on
  the host CPU (509-606 s a clip).
- ex1 (case x): only its controls were rendered and measured (0.068 / 0.157 and 0.074 / 0.153; Chili's start +
  last frame clip 0.108 / 0.242). Its first passes exist; up-046-fl-cx-s42.safetensors exists; no second pass.
- Worker `cpu1094c` stopped 07:10 PST with `ttp detach --stop cpu1094c` (the 030-fl-cx-s42 upscale and the paused
  reference went with it). `data/t1094/ref/off` exists: a restarted worker does not start the reference.
- fp32 reference: forward 2 of 8, block 33 of 50 at 06:08 PST, then starved: the worker pauses it while an upscale
  runs and upscales ran back to back from 06:09 PST. 46 s a block: about 5 h for pass 1 at 736x416, about a day
  with pass 2. Checkpoints in data/t1094/ref/p1 (resumable with ref1094.sh after removing ref/off).
- Rank line "1094" removed from harness/bin/fasth3-blx04-ranks.json. Ledger entries 6822 (data folder) and 6823
  (result folder) on blx04 stay until their end dates.
- Left for a follow-up, only on a new go: second passes for hedgehog 2p-030 and ex1 2p-046 (upscaled latents
  kept), hedgehog seed 43, a device port of the upscaler.
- 07:12 PST update (turn 3981.2): one more clip, the hedgehog seed 42 two-pass clip: already rendered by job 900
  and measured, so no 4th job. Its report went out as a note at 07:20 PST; TABLE.txt names the update.
  Reused controls copied into the result folder's clips/ (9 clips there).
