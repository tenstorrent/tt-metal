# t1036: single-pass sweep at 1344x768 (10Eros-Max v1.0 Turbo, dense, 10 s)

Order o278, item 2 of the order of work in chat message 1795. `no_push`: measurement and look only.

## What runs
- 48 cells: seeds 6, 15, 7 (prompts in `cases.json`, from t1022's study cases) x 8 and 12 forwards x video shift 12
  and 6 (audio shift 3) x served and exact math x Euler and LCM. 46 are rendered; the two seed-6 served Euler
  8-forward clips are task 1030's job 544 clips (`shift_s6_f8_sh12.mp4`, `shift_s6_f8_sh6.mp4`: same tree, binaries,
  prompt, noise, settings, export preset).
- `run1036.sh <commit> <served|exact>`: one broker job, one model load (the math is set at the load), an untimed
  4-forward warm-up clip, then the label's clips in blocks of one step schedule, as many as fit in 570 s; exit 7 =
  out of time, a rerun resumes from the clips on disk. `drive_t1036.py` is the pytest driver it copies into the tree.
- `chain1036.sh 4dd5215c522c`: served jobs, then exact jobs, each through `blx04-submit.sh` (device-lint first), one
  at a time; after each job `post1036.py numbers <label>` (copy to the result folder, shimmer, times.json) and a
  `ttp note "result: single pass ..."` with the job's rows. Launched with
  `ttp detach chain1036 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1036/chain1036.sh 4dd5215c522c`.
  `chain1036.results` has one line a job (PST); `chain1036.done` holds the chain's exit code.
- Data: `/home/smarton/fasth3/data/t1036/` (tree-4dd5215c522c and dit_cache are reflink copies of 1030's; the
  kernel cache is 1030's, read in place; out/4dd5215c522c-served, -exact).
- Result folder: `/home/smarton/fasth3/private/dense-parity-v1t/single-pass/` (clips, crops/, stills/, index.html,
  shimmer.jsonl, times.json, SINGLE.txt, RULES.txt).

## LCM check (before the first job; nothing changed)
Task 1030's host-side step in the tree copy (`_t1030_sampler == "lcm"`): `x0 = x + sigma * v` (our model output is
`x0 - noise`), then `x = (1 - sigma_next) * x0 + sigma_next * fresh noise`, no noise at the last step.
It matches ComfyUI:
- `sample_lcm` in https://raw.githubusercontent.com/comfyanonymous/ComfyUI/master/comfy/k_diffusion/sampling.py:
  `x = denoised; if sigmas[i + 1] > 0: x = model.inner_model.inner_model.model_sampling.noise_scaling(sigmas[i + 1],
  noise_sampler(sigmas[i], sigmas[i + 1]), x)`.
- `CONST.calculate_denoised` (`model_input - model_output * sigma`; ComfyUI's output is `noise - x0`, ours the
  negative) and `CONST.noise_scaling` (`sigma * noise + (1.0 - sigma) * latent_image`) in
  https://raw.githubusercontent.com/comfyanonymous/ComfyUI/master/comfy/model_sampling.py; the sigma lists equal
  `simple_scheduler` (comfy/samplers.py) over `ModelSamplingDiscreteFlow` with `time_snr_shift(shift, t)`.
- `class MiniMaxH3` in comfy/supported_models.py: `sampling_settings = {"shift": 12.0, "audio_shift": 3.0}`.
- Not the same: the fresh noise. ComfyUI's `default_noise_sampler` draws from the request seed's generator on the
  latent's device; ours draws video then audio from a CPU generator seeded seed + 1. `comfy/ldm/minimax/model.py`
  was not read.

## Look rules (rule-first)
In `RULES.txt` of the result folder and `looks.json` here, each written before any crop of a new clip was opened.
- Seed 6 (written 2026-11-29 23:20 PST): crop 320:280:650:315 (w:h:x:y), frames 150-155 at 2x. Yes only if in all
  six frames the face reads as one face (two eyes, nose, mouth in the usual places), the features keep place and
  shape from frame to frame, and the skin is not broken into dots or patches that change each frame.
- Seeds 15 and 7 (written 2026-11-29 23:23 PST, first job still queued): the 320x280 window with the most fine detail that
  changes frame to frame in the study dense clip (`region1036.py` on t1020 `dense_s15.mp4`, `dense_s7.mp4`): seed 15
  320:280:844:368 (back counter: pots, tap, knives, plates, tiles), seed 7 320:280:792:488 (rear wheel: spokes, chain,
  shock spring). Full wording in RULES.txt; boxes in `boxes.json`.

## Full H3 reference (like for like)
The order's 0.062 is the chat agent's `/home/smarton/chat-run/ref/h3-cam-ex1-t2v-10s_6.mp4` (full H3 as served, seed
6's prompt): 1344x768, 243 frames, x264 with the ultrafast options at crf 20 (read from the file's x264 header), the
same size and export preset as this sweep's clips. The same folder has full H3 on seeds 15 and 7 (frame 152 shows
the chef at the steel counter and the red motorcycle: the study's prompts). Measured here 2026-11-29 23:30 PST with
this task's copy of shimmer.py (`data/t1036/look/ref_shimmer.py`): seed 6 0.062 (the chat agent's number again),
seed 15 0.088, seed 7 0.083; mean 0.078. In the result folder as `fullh3_reference.jsonl`; SINGLE.txt gives each
setting's shimmer as a multiple of full H3's on the same seeds.

## Timing rules used
- Blocks of one schedule; the first clip of a block (and of a resumed job) writes the adaLN table: `setup_s` in
  times.json, left out of the cell's cost (`steady_render_s`).
- Reconcile per clip: forwards x steady forward + set-up + step jitter + other denoise + encoder + audio + vae +
  residue = render_s (`reconcile_gap_s` = 0).
- No scoring beside a job: post1036.py numbers runs between jobs, and makes the 2x crops and look sheets of the
  job's clips too (crops/sheets/: `wide_*` the rule's box, six frames, at 0.81x; `close<n>_*` closer cuts at 2x or
  more; `frame152_*` the whole frame at half size with the box drawn).

## State
- 2026-11-29 23:22 PST: chain launched (detached, run 3751), blx04 job 557 = served.1 queued behind quad's 555 and
  FastH3's 556 (t983). Hand-off `waiting` on `bash tt-project/t1036/wait1036.sh served` (then on
  `bash tt-project/t1036/wait1036.sh all`).
- 2026-11-29 23:48 PST: blx04 power-cycled by its broker (1 of 32 chips off the bus after quad's job 555, which the
  broker had preempted; idle escalation). Job 557 never started: `expired` in the queue, `out/` empty, no clip lost.
  The chain died with the host. 23:51 PST: chain relaunched (run 3759, `ttp detach chain1036 --resumable --idle-ok
  ...`, same command); it adopted 557 as expired (no try) and submits served.2. `wait1036.sh` reads run 3759's rc.
  Ledger entries for the data and result folders: #6728, #6729.
- 2026-11-30 00:28 PST, job 572 (served.2): exit 7 after 516.8 s with three clips left is the job script's own
  out-of-time stop, not a fault: the driver's deadline is 540 s from the job's start, 29 s were left and the next
  12-forward clip needed about 37 s, so it stopped before starting it; job 577 (served.3) rendered the three in 156 s.
  No cell is lost this way: each job is at most 600 s (never 1200), one model load, and the chain resubmits a label
  until its clips are all on disk (up to 8 ran jobs a label). Exact math (about 30 s and 44 s a clip, about 120 s of
  load and warm-up a job) needs about 3-4 such jobs for its 24 clips.
- 2026-11-30 01:08 PST: served done, 24 of 24 (jobs 572, 577; two clips reused from 1030's job 544). 01:10-01:20 PST:
  the 24 served looks written into `looks.json` (seed 6 face: 0 of 8 yes; seed 15 counter: 7 of 8; seed 7 wheel: the
  four LCM clips yes, the four Euler clips no). `closer1036.py <stem> <cx> <cy> [size] [zoom]` makes the closer cuts
  used for them (`crops/closer/` in the result folder; window centres read off the wide sheets, as the camera pans).
- 01:15 PST, the coordinator's update of 00:38 PST: (1) 0.131 here against the ladder's 0.128 for seed 6, 12 forwards,
  shift 12, served, Euler: the same frames bit for bit (1030's lossless render of job 549 encoded with 24 x264 threads
  equals this sweep's export, PSNR inf, and reads 0.131); the ladder's number came from a copy encoded afterwards
  with 12 threads (1 thread: 0.125). The table uses the pipeline's own export (24 threads, as the full H3 reference
  clips). Record: `reconcile_s6_12f_sh12_served_euler.txt` in the result folder and a note in `looks.json`.
  (2) the job 572 line above. (3) `post1036.py page` compares the served means with the first look posted in chat
  and writes line 2 of SINGLE.txt only if one differs (none does; 12 forwards, shift 6, LCM 0.121 is new).
- 01:23 PST: line-1 rule appended to RULES.txt before any exact-math clip existed (job 581 = exact.1 still queued):
  a setting counts only if its seed-6 face call is yes; of those the lowest three-seed mean is named; if none
  counts, `none below <lowest mean of all 16 settings>`. Interim index.html and SINGLE.txt written (served only).
- Checks done: all seed-6 clips share the noise hash (the two reused ones too); 0 program cache misses in the 24
  timed served clips; host load 35-57 during the jobs (others' CPU work); every clip and the three full H3 reference
  clips were encoded with 24 x264 threads (x264 header).
- 2026-11-30 03:04 PST: exact done, 24 of 24, chain done fail=0. Jobs: 581 (exit 7 = out of time, 13 clips, 01:45
  PST), 586 (exit 7, 9 clips, 02:22 PST), 593 (completed, 2 clips, 03:02 PST; it waited 02:27-02:49 PST on the
  two-FastH3-jobs gate). 0 program cache misses in the 24 timed exact clips, reconcile gaps 0.
- 03:13 PST (run 3778): the 24 exact looks written into `looks.json` (seed 6 on closer cuts, seeds 15 and 7 on the
  sheets). Over all 48: seed-6 face 0 of 16 yes; seed-15 counter 15 of 16 (only served 8 forwards shift 6 Euler no);
  seed-7 wheel 8 of 8 LCM yes, 0 of 8 Euler yes. Line 1 by the line-1 rule: `closest to full H3: none below 0.110`
  (exact math, 12 forwards, shift 12, LCM: 0.097, 0.128, 0.106; 45.5 s; the same on served math 0.116 at 25.1 s; full
  H3 0.078). `post1036.py page` now prints the summary in SINGLE.txt; final SINGLE.txt (95 lines) and index.html (48
  clips, none unjudged) written. Sent: `ttp note` result, sulphur note 08a0d7b98b595cbb, receipt on o278.
- Not done, with the reason (also in `looks.json` notes): no PSNR/PCC (every switch changes the sample), no VBench
  and no audio check (nothing lands and no setting passed the face rule).
- Data kept: `/home/smarton/fasth3/data/t1036/out` (889 MB: the 46 exported clips and their audio arrays; no lossless
  video was written), ledger entries #6728, #6729. Nothing is left to do in this task.
