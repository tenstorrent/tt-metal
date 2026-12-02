# Task 1125 STATE (written 03:52 PST 12-02; the text under "Earlier state" is history)

Running again under the user's message 2377 (01:00 PST 12-02). Run folder: tt-project/state/runs/4134.

## Done
- Loader compare, CPU: v1t (02:36 PST) and v1n (03:23 PST): 531 of 531 tensors bit-equal on both loaders, curve lookup
  equal, no PDD head bank; one difference, rope.inv_freq (ComfyUI takes the file's bf16-rounded values, ours exact
  fp32, at most 0.37%). Records: /home/smarton/fasth3/data/t1125/loadercmp{,-v1n}/loader-compare.json.
- RULE.txt: the R2 addition (02:49 PST) and the part (c) rule (03:25 PST). DIFF.txt: loader results and the code read.

## Running (detached; pids are of this run)
- `r2chain` (r2chain.sh): the ComfyUI CPU reference, one fp32 process at a time under the host memory rule. Hedgehog
  (ref/ex4-s44) on forward 2 since 03:23 PST, 17-24 min a forward, ends about 05:30-06:15 PST; then the text clip
  (ref/text-c4), about 2.4 h more. Decisions: /home/smarton/fasth3/data/t1125/ref/chain.log.
- `twr` (chain1125.sh twr v1t.r ...): the six device twins at 448x256 (arms c, e, l for text c4 seed 42 and hedgehog
  ex4 seed 44). Broker job 141, submitted 03:17 PST. Results: /home/smarton/fasth3/data/t1125/out/v1t.r/.
- `pc` (pc1125.sh): after twr ends, chain pv (ErosMax at 8 and 6 forwards: arms t, e; the card arm k at 8) and chain
  pm (Mystic 0.25 at 8: e, k, t if time allows). Results: out/v1t/, out/m025/.
- `aft-twr`, `aft-ref` (after1125.sh): when twr ends / when ref/ex4-s44/done.json exists, cmp1125.py and look1124.py
  write /home/smarton/fasth3/private/turbo-sampler/reference/{cmp-twr.txt,look-twr.txt,cmp-ref.txt,look-ref.txt}.

## Next
1. Read reference/cmp-twr.txt (forward 1 of arm c against x0-0 is the first number) and look-twr.txt; notify.
2. When the hedgehog reference has frames: look-ref.txt (softness, darkening of the opening frames) beside the
   front-door numbers (/home/smarton/chat-run/hf/page/method-hh.txt); notify. Then the sheet under reference/.
3. Proof arms: crops first, then numbers, by RULE.txt part (c). Only if "full attention is cleaner" holds: the small
   commit that takes the low-step file out of the tree's sparse-attention table (model: 81d383b479ef), on a branch
   from origin/ltx-rt, with its test, checks, device run, landing and the note to sulphur.

## Earlier state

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
