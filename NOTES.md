# Task 1125 STATE (written 23:22 PST 12-01)

Held by the user's stop of 22:50 PST 12-01 (message id 2334): "Stop using sulphur/eros/mystic!! Get the lightx2v and
hyperflow to work correctly first before worrying about sulphur and variants!" Nothing here resumes until the user goes
back to the variants (state/user-restart-variants).

## Stopped at 23:21 PST 12-01
- Chain `t1125-j1` stopped with `ttp detach --stop`; blx04 broker job 097 (Turbo, all dense, 12 clips) cancelled while
  still queued. It never ran: this task rendered no Turbo or Mystic clip.
- ComfyUI reference R2 (order 2329): never launched. Device twins: never queued. Reference sheet: not started.
- `ref1125.py` is written and NOT run, not even its `--noise-only` mode: untested.
- The download of ComfyUI's H3 text encoder (started 23:09 PST for R2) ended by itself at 23:28 PST: the process guard
  refused my kill of its curl. All three files match their lfs sha256 (comfy-models/SHA256SUMS). Nothing of this task
  runs any more.

## Ruled out (by reading, no render)
- "FastVideo's PDD student re-noises between steps": it does not. One Euler step a block:
  FastVideo a04639fa976d `minimax_h3_denoising.py:213-215`, `scheduling_minimax_h3.py:178-181`. The re-noise step exists
  (`scheduling_minimax_h3.py:161-177`) and only Pika H3 Flex uses it (`pika_h3_flex/stages/denoising.py:53-55`).
- A guidance difference: none on any side (ours one forward a step; ComfyUI BasicGuider; FastVideo 1.0 only,
  `minimax_h3_input_preparation.py:59-60`).
- A sigma-list or shift difference to the card: none (ours `scheduler.py:67-97` equals ComfyUI's simple list at shift
  12/3 to 5 digits; task 1062 RECIPE.txt item 12).
- A difference between ComfyUI's LCM on its scaled audio latent and ours on the audio's own schedule: none, by algebra
  (ComfyUI carries audio at shift/audio_shift = 4, `comfy/ldm/minimax/sampling.py`; (sv/sa)(1-sa) = 4(1-sv)).
- Our LCM step against ComfyUI's: the same rule (ours `scheduler.py:184-203`; ComfyUI 89f6f3d5e3c6
  `comfy/k_diffusion/sampling.py:1083`), the same noise seed rule (seed+1, own generator; ComfyUI `:78`). Not yet shown by
  a render.

## What differs (notified 22:48 PST 12-01)
- Ours steps the Turbo file with Euler by default (`policy.py:344`, `pipeline_minimax_h3.py:4343`) at 6 served forwards.
  The card's v1.0 text and its ComfyUI workflow use LCM/simple at 8 steps. Sigma list, shift 12/3, no guidance: the same.
- The card's workflow also has: a 10% sparse-attention node (node pack), a second pass (learned latent upscaler, 3
  steps, linear_quadratic, denoise 0.3), a first pass at 0.3 MP, quantized DiT, text encoder and VAE files.
  Workflow: LokkenJP/TenEros_Max_optimized_learned @ b4c7a828e2dc, `SampleWorkFlowTwoPassOptimized/Previous Hybrid
  ErosMax/H3_Turbo_2Pass_ErosMax_v1_simple_v4b.json` (sha256 d55df626adda8c96...), linked from the card
  TenStrip/10Eros-Max @ a1da02c55bcc README lines 19-20; card README line 25 (LCM/simple 8-12 steps) and line 36
  (8 step Euler/Simple): the card names both samplers.
- No record shows that Chili runs the 10Eros weights (46 job records, /home/smarton/chat-run/ref/chili-jobs/).
- Step-1 lead only: on task 1039's clips LCM and Euler look alike in time (LCM somewhat crisper, not steadier).

## What exists
- /home/smarton/fasth3/private/turbo-sampler/: DIFF.txt, RULE.txt (written 22:27 PST 12-01, before any clip was opened),
  TOOL/crops.py, TOOL/tprofile.py, crops/step1/ (task 1039's clips reread). clips/, pairs/, strips/ are empty; no TABLE.txt.
- tt-project/t1125/: drive_t1125.py, run1125.sh, chain1125.sh, prep1125.sh, post1125.py, strip1125.py, blx04-submit.sh
  (device arms e/l/g, dense, 10 s 1344x768), venv1125.sh, fetch1125.sh, ref1125.py (untested), spec-j1.txt;
  j1.state names cancelled job 097: delete j1.state before the chain is used again, or it adopts the dead job.
- /home/smarton/fasth3/data/t1125/: comfyui/ (clone at 89f6f3d5e3c6, untrusted: never run Python from inside it),
  comfy-venv/ (its requirements only), comfy-models/ (ComfyUI's H3 audio VAE, video VAE and text encoder from
  Comfy-Org/MiniMax-H3 @ 4b53a35), card/ (README, workflow json), tree-3159993419c8/, dit_cache/, jit/,
  frames/ex4-first.png, cases.json; ref/ and out/ are empty.
- Worktree tt-project/worktrees/t1125 at 3159993419c8 (the ltx-rt tip of 22:26 PST): no code change.

## What was next (when the user goes back to the variants)
1. R2: run `ref1125.py --noise-only` (ComfyUI's start noise and
   LCM's per-step noise for seed 42), then the full run detached on cores 28-31,60-63 (4 threads), c4 prompt
   (/home/smarton/fasth3/data/t1124/c4-prompt.txt), 448x256, 107 frames; expect 2 to 2.5 h.
2. Twins on blx04 with that noise: as served at 6 and 8 forwards; full attention with every speed default back, Euler
   and LCM; main cannot load the Turbo file (task 1108). Compare the clean estimate after each forward with ComfyUI's.
3. Sheet rule into RULE.txt before the reference clip is opened; then the sheet, the 10 s rows of job 097's plan
   (spec-j1.txt), Mystic 0.25, and a fix only if a candidate holds by RULE.txt.

## Run of 01:42 PST 12-02 (attempt 2): still held, nothing run
- The spec's update of about 01:30 PST 12-02 says message id 2377 lifts the stop for this task (loader compare, ComfyUI
  reference R2, proof arms). The Restrictions shown to this run and tt-project/harness/CHARTER.md (line 91, file last
  written 23:17 PST 12-01) still carry "Base models first" (message id 2334) with no exception, and its probe
  `test -e state/user-restart-variants` fails. Restrictions outrank the task, so nothing was rendered, read, measured,
  queued or launched.
- Checked read-only at 01:46 PST: `ttp detach --list` shows only the ended t1125-j1; no t1125 process; no t1125 job in
  blx04's broker list; `tp-commit --check` lists none of this task's files.
- Resume point is unchanged ("What was next" above), with the 01:30 PST scope first: (a) loader compare on CPU,
  (b) R2 at 448x256 on free cores among 16-31,48-63, (c) the proof arms behind the base-model jobs.
