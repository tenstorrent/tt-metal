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
- At the wake: read `chain1036.results` (one line a job, with rows), then the sheets in
  `/home/smarton/fasth3/private/dense-parity-v1t/single-pass/crops/sheets/` by the rules in RULES.txt; write each
  call into `looks.json` (`looks`: stem -> "yes" or "no: why"); when all 48 are in: line 1, summary, notes, card in
  looks.json, then `fasth3-cpu python post1036.py page` -> index.html and SINGLE.txt; notes (`ttp note`, `--to
  sulphur`), `ttp obligation progress o278` and `receipt o278`.
- Checks left for the result: noise hash of the new seed-6 clips against the two reused ones; program cache misses
  of the timed clips (times.json); host load of each clip; where full H3's 0.062 was measured (size, encode).
