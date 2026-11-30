# Task 1037: the card's two-pass in its real form (learned latent upscaler, LCM, fresh noise)

Order o278. Measurement and look only: nothing lands (`no_push`). Result folder:
`/home/smarton/fasth3/private/dense-parity-v1t/card-workflow/real/`. Data: `/home/smarton/fasth3/data/t1037/`.

## Step 1 (done): the workflow's learned latent upscaler runs on the host as published: yes
- Weights: huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler (Apache-2.0), HF commit 85a01870, file
  `minimax_h3_latent_upscaler_2d_conv_v1/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors`, 364,308,928 bytes,
  sha256 6e0f35692784ba2376704a48a90fb07f90aef76ef21200d5525d6627a54fe909, in `dl-weights/` (its own folder).
- Node code: github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler (MIT), commit f34cadb19f10fee7e36091b690cac39b4eb40573,
  in `dl-node/`. Read, not imported: the one module class `VideoLatentResizer` is copied into `h3up_model.py`.
  No install script run, no pickle loaded; every Python that reads the files runs with -I and takes paths as arguments.
- `upscale1037.py`: 262 tensors, 182,140,312 parameters, all keys matched; latent [1,24,72,32,56] -> [1,24,72,48,84]
  (factor 1.5 a side), sharpness tier 1, 32-frame chunks as the workflow node sets; host fp32 on CPU where the
  workflow runs cuda fp16. 746 s a clip on 4 threads (cores 16-23). Not a serving number.
- Latent space (corrected 2026-11-30 01:40 PST; the first version of this note was wrong): the node does
  (s - LATENTS_MEAN) / LATENTS_STD before the network and out * LATENTS_STD + LATENTS_MEAN after it (node file lines
  104-119, 1110-1115) on the ComfyUI LATENT. ComfyUI's H3 latent format is the identity (comfy/latent_formats.py
  `MiniMaxH3Video`: scale_factor 1.0, no mean or std; copy in data/t1037/dl-comfy-lf/), so that LATENT is the
  denoiser's own space = the pipeline's denoise latent. The node's step is therefore applied to the pipeline's
  latent (`upscale1037.py --space node`, the default; the 24 means and stds are read out of the node file as text
  and equal the pipeline VAE config's). Measured with `space1037.py` on seed 6, latent frames 30-34, against the
  plain resize of the same frames: node step: spread 0.975 (resize 0.919), mean channel correlation 0.87; latent
  straight in (the first run): spread 7.70, correlation 0.06; the inverse step: spread 13.6, correlation 0.10.

## Step 2: what runs
- Workflow: huggingface.co/LokkenJP/TenEros_Max_optimized_learned, SampleWorkFlowTwoPassOptimized,
  'Previous Hybrid ErosMax/H3_Turbo_2Pass_ErosMax_v1_simple_v4b.json'. First pass 8 steps, lcm, simple, shift 12
  video / 3 audio; latent upscaler node (sharpness 1) to 1 MP; second pass linear_quadratic 3 steps denoise 0.3
  = sigmas 0.813, 0.618, 0.347, 0; then an RTX pixel upscale x1.3 (not run here).
- Small size 896x512 = 0.459 MP: the size the factor 1.5 turns into 1344x768. The card says 0.4-0.6 MP; the workflow
  file's default is 0.3 MP (its note: try 0.4 or 0.5). The file's own ratio (0.3 MP -> 1 MP, about 1.83 a side) is
  not run: a named difference.
- LCM step x = (1 - s_next) x0 + s_next noise, checked in ComfyUI's source:
  comfy/k_diffusion/sampling.py `sample_lcm` (x = denoised; then `model_sampling.noise_scaling(sigmas[i+1], noise, x)`;
  `default_noise_sampler` seeded seed+1); comfy/model_sampling.py `CONST.noise_scaling` = sigma*noise + (1-sigma)*latent,
  `CONST.calculate_denoised` = input - output*sigma; comfy/samplers.py `simple_scheduler`, `linear_quadratic_schedule`,
  `KSampler.set_steps` (denoise < 1); comfy_extras/nodes_minimax_h3.py `MiniMaxH3SigmaShift` (audio sigma by
  `time_shift_sigma`). URLs: https://raw.githubusercontent.com/comfyanonymous/ComfyUI/master/<path>.
  Our noise stream is torch's with the same seeds, not ComfyUI's bit for bit.
- The second pass denoises video and sound together from (upscaled video, first-pass sound), both re-noised at the
  first sigma; its sound is dropped and the first pass's sound is kept, as the workflow does.
- Device jobs (blx04 broker, 600 s, preemptable, one model load each): `small` renders the 896x512 passes of seeds
  6, 15, 7 and saves the latents, then decodes seed 6's small pass at its own size (coordinator update 23:07 PST);
  host upscale (`fasth3-cpu`, about 37 min for three); `full` runs the 1344x768 passes from the saved latents.
  Dense attention, served math, /home/sulphur/models/v1/v1t.safetensors (read only), 243 frames, tree of ltx-rt
  4dd5215c522c with task 1030's guarded LCM edit.
- Queue order: task 1036's (single-pass sweep) jobs go first when both wait (`yield_1036` in chain1037.sh).

## Order o302 item 1 (user msg #1829, update of 01:48 PST 11-30): our LCM step against ComfyUI's sample_lcm
What this task's runs use, and what its record shows (no new run was made for it):
- Step: yes. Tree copy `data/t1037/tree-4dd5215c522c/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py`
  lines 4283-4310 (task 1030's edit): x0 = x + sigma * v, then x = (1 - sigma_next) * x0 + sigma_next * noise, no
  noise after the last step. ComfyUI: x = denoised, then `noise_scaling(sigmas[i+1], noise, x)` when sigmas[i+1] > 0.
- Fresh noise each step: yes. `torch.randn` at every step from one generator seeded seed + 1 (drive_t1037.py line
  277), as ComfyUI's `default_noise_sampler` (seed + 1). The values are not ComfyUI's bit for bit: torch's CPU stream
  over our row layout, video rows then sound rows.
- Simple schedule: yes. Job 573's recorded sigmas (results.jsonl `video_sigmas`, `audio_sigmas`) are 1, 0.9882,
  0.973, 0.9524, 0.9231, 0.878, 0.8, 0.6316, 0 (video, shift 12) and 1, 0.9546, 0.9, 0.8333, 0.75, 0.6429, 0.5, 0.3,
  0 (sound, shift 3); ComfyUI's `simple_scheduler` over its 1000-entry shifted table gives the same within 0.0001.
- Not the same: the edit is a diagnosis switch that never landed (`_t1030_sampler`); it keeps the latent in fp32 on
  the host and uploads it each step, where the served Euler step runs on the device in bf16. Landing LCM needs its
  own step in the tree; the rows measured so far are of this host form.

## Files
- `chain1037.sh` (reboot-safe: chainlib state `chain1037.state`), `run1037.sh`, `drive_t1037.py`, `cases.json`,
  `blx04-submit.sh`, `upscale1037.py`, `h3up_model.py`, `post1037.py` (numbers | crops | page), `shimmer.py` (the
  relayer's, byte-identical copy), `region1037.py`, `boxes.json`, `RULES.txt` (look rules and the line-1 rule,
  written before any result).
- Job outputs: `/home/smarton/fasth3/data/t1037/out/4dd5215c522c/` (`results.jsonl`, `upscale.jsonl`,
  `<seed>-small.safetensors`, `<seed>-up.safetensors`, `<seed>-real.mp4`, `s6-small.mp4`, `s6-small.yuv.npy`).
- `chain1037.results`: one line a step. `chain1037.done`: the chain's exit code.

## Timing rule (times.json `parts`)
small pass = small job's render minus its sound decode; full-size pass = full job's render minus its prompt encode,
sound decode and video decode; decode = the first pass's sound decode + the full-size video decode. The full job's
prompt encode and sound decode exist only because it is a second process (counted once, named). Device seconds =
small pass + full-size pass + decode; the host upscale is beside it. Budget for a device upscale = single-pass render
of the same seed minus device seconds (an estimate). Gap = device seconds minus 3.7 s.

## State
- 2026-11-29 23:44 PST: the host rebooted (broker's own power cycle for a chip); nothing was lost (no job submitted yet).
- 2026-11-29 23:53 PST: chain launched detached with --resumable (run 3756; rc file
  tt-project/state/runs/3756/chain1037.rc). blx04 job 573 = small, queued behind quad's 571 and task 1036's 572.
- 2026-11-29 23:59 PST: rules, post script and these notes committed; hand-off waiting on the chain.
- 2026-11-30 01:36 PST: the first chain ended (jobs 573 small, 580 full; rows 0.094 / 0.079 / 0.095). VOID: the
  upscales were made with the latent straight in (see step 1's latent-space note); `latstats1037.py` shows the
  upscaled latents (spread 7.67, channel means to -25) and the second pass's latents (channel spread 0.12-0.85) are
  not valid. Their files are in `out/4dd5215c522c/void-asis/` (README.txt there), their rows out of results.jsonl and
  real/shimmer.jsonl. Job 573's small passes and the s6-small-pass row (0.172) stand.
- 2026-11-30 01:46 PST: `upscale1037.py` applies the node's step and refuses to write a latent that fails its
  space check (mean channel correlation with the resize >= 0.4, spread 0.6-1.8 times the resize's); checked on 4
  frames of seed 15 (correlation 0.84, spread ratio 1.05). `chain1037.sh` relaunched for the rerun: host upscale of
  the three seeds, then the full job under the key full-node.<try>, then post1037.py numbers.
  Detached from run 3768 (rc file tt-project/state/runs/3768/chain1037.rc); upscales end about 02:25 PST, the
  full job and the numbers about 02:45 PST if the queue is short. At the wake also check upscale.jsonl (space node,
  sane true) before reading any row.
- 2026-11-30 02:51 PST: the rerun chain ended clean (upscales in the node's space: correlation with the resize
  0.854-0.866, spread ratio 1.03-1.07; blx04 job 589 = the full-size passes, exit 0, 155 s). Rows, all 1344x768 in
  the pipeline export preset: s6-real 0.138, s15-real 0.146, s7-real 0.123, s6-small-pass 0.172. Device seconds
  13.33 / 13.47 / 13.65 (host upscale 604 / 639 / 640 s beside them).
- 2026-11-30 02:59 PST: looked at the crops by RULES.txt (no box moved) and wrote `looks.json`; `post1037.py page`
  wrote index.html, REAL.txt and the RULES.txt copy in the result folder. Line 1: no. (a) fails on seeds 6 and 15
  (0.138 against 0.133, 0.146 against 0.136; seed 7 0.123 against 0.133 passes), (b) fails (seed 6's face does not
  hold; it is already lost in the small pass). Seed 15: no (knives fade in on the rail); seed 7: yes on the spokes
  only (front wheel in the box; no chain, sprocket or spring to judge). Notes sent: `result:` note, sulphur note
  67909811d4485745. Receipt for o278 recorded. The task is finished; nothing lands.
- (done at the 02:51 PST wake) At the wake: read chain1037.results and chain1037.log (the ROWS line), results.jsonl for errors; if post1037.py
  numbers did not run, run it (fasth3-cpu python post1037.py numbers). Then look at
  real/crops/sheets/wide_*.jpg, close*_*.jpg and frame152_*.jpg by RULES.txt (a moved box goes into boxes.json
  box_at / zoom_at by clip stem, then post1037.py crops again); write looks.json (line1, looks by row name
  s6-real, s15-real, s7-real, s6-small-pass, summary, differs, notes); post1037.py page -> index.html, REAL.txt;
  ttp note "result: real two-pass <line 1>", ttp note --to sulphur (line 1 and the path, [Authored by AI]),
  ttp obligation receipt o278, tp-commit, result.json with the chat message.
