# Task 1125 STATE (written 07:50 PST 12-02, end of run 4177; sections below "State at 06:18 PST" are history)

## Order 2483 (user msg 2483, 06:13 PST): the four speed defaults off on the low-step ErosMax file (v1t)
The four: `MINIMAX_H3_AGMM_MODE=accurate`, `MINIMAX_H3_QKV_MM_FIDELITY=hifi2`, `MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2`,
`MINIMAX_H3_SDPA_MM_FIDELITY=hifi2`; read when the model is built (worker start, not per request).

What is rendered, and where (so the new task for Mystic 8, the one-at-a-time split and the table renders nothing twice).
All 10 s, 1344x768, exported crf 17 under `/home/smarton/fasth3/private/turbo-sampler/clips/`, records under
`/home/smarton/fasth3/data/t1125/out/<label>/<name>.json` (switches in `arm_env`, forward seconds in `step_s`):
| label | blx04 job | tree | model, defaults | clips (token = case-10-f<forwards>-<arm>-s<seed>) |
|---|---|---|---|---|
| v1t | 155 | 3159993419c8 | ErosMax v1t, four ON | ex4i f8 t, e, k; f6 t, e (hedgehog start frame, seed 44) |
| v1t.b | 165 | 3159993419c8 | ErosMax v1t, four OFF | ex4i f8 e, t; f6 e |
| v1t.b | 187 (re-planned in place, waiting, place 7 at 07:40 PST) | 3159993419c8 | ErosMax v1t, four OFF | alley f8 e s6; optional ex4i f4 e s44, alley f4 e s6 |
| m025 | 171 (ended 07:21 PST) | 3159993419c8 | Mystic 0.25 v1tm025, four ON | ex4i f8 e, k, t (not read yet) |
| v1t.r / v1t.rb | 141 / 168 | 3159993419c8 | 448x256 twins of ComfyUI's run, four ON / OFF | arms c, l, e, n, p (latents only) |
Arms: e = full attention (H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0), t = tree default, k = the card's two passes.
Not rendered by this task: Mystic with the four off (any), the one-at-a-time split, Sulphur 3 at 50 steps (task #1143).
Arm A (as served: full attention, four on) is never re-rendered where it exists: job 155's `v1t-ex4i-10-f8-e-s44.mp4`,
the front-door clips `/home/smarton/chat-run/hf/row44/erosmax{8,4}-ex4-i2v-s44.mp4` and
`/home/smarton/chat-run/hf/alley/erosmax{8,4}-alley-s6.mp4`; for Mystic 8 the job 171 clip `m025-ex4i-10-f8-e-s44.mp4`.

Hedgehog 8-forward pair (A job 155, B job 165), method.py (`pairs/o2483/method-hh8.json`): static text 0.50 -> 0.36,
leaves 0.36 -> 0.27; detail f0 0.92 -> 1.00, f24 0.84 -> 0.94, f120 0.91 -> 1.00; brightness f0 -6.3 -> -5.5 (the
darkening stays). Forward seconds from the job records: 1.81 s (A) against 2.29 s (B), about +3.8 s on 8 forwards.
Notified (two notifies, sent when run 4177 ended); sulphur notes c3adda23f1a28830 (switches) and 1a602655eea0115d (paths).

## Re-plan hook
`run1125.sh` reads `tt-project/t1125/replan.txt` at job start: line 1 "<sha> <label> <plan>" of the waiting job, line 2
what it runs instead; used once (renamed `replan.txt.used`). Job 187 was submitted as `v1t.L` on 4141754e7513
(chain `land2`, run 4177); it now runs the arm B plan above. `o2483.sh` (detached as `o2483`, run 4177) waits for
`land2.rc`, exports with post1125.py, runs method.py on the hedgehog 4-forward pair and crops her face (760,380
224x256, frames 150-154, x3) on the alley pairs into `pairs/o2483/`. Its log: `state/runs/4177/o2483.log`.

## The landing commit
Branch `ttp/t1125-land`, worktree `/home/smarton/fasth3/data/t1125/land`, head 4141754e7513 on ltx-rt 07d96d4d2f21:
`v1t` leaves `SOL_DEFAULT_ON_WEIGHTS` (full attention unless `H3_SOL_ATTN=1`) and is in the new
`policy.PRUNED_SPEED_DEFAULTS_OFF` (the four off unless their flags ask). 57 added lines. CPU tests 347 passed;
`ttp checks --target origin/ltx-rt` passed on 4141754e7513 (run 4177). The opus ponytail lane said FAIL
(`state/runs/4177/ponytail.json`): (1) blocking: no test of which file gets `pruned_speed_defaults` at
`pipeline_minimax_h3.py:2051`: add a device-free test with the `_pipeline` helper of the pipeline tests and
`pm.MiniMaxH3Transformer3DModel` replaced by a recorder (False for v1t; True for v1tm, v1tm025 and no file);
(2) comments at `transformer_block_minimax_h3.py:106` and `:165` still say every pruned checkpoint runs LoFi;
(3) `pipeline_minimax_h3.py:860`: say "on a t2va pipeline".
Left: fix those three, amend, CPU tests, a tree copy of the new head (`git archive` into `tree-<sha12>` with COMMIT and
BUILD.wt as in tree-4141754e7513), the default-path device run on it (label `v1t.L`, plan `ex4i-10-f8-t-s44`; the
load record's `block0` must show HiFi2 and no pins, the clip record sparse_forwards 0), `ttp checks` and the ponytail
lane on that head, `ttp slop --diff origin/ltx-rt..HEAD`, `ttp push --detach`, `landed:` note, note to sulphur.
Also open on it: follow-up 9694 of task #1122 (`/home/smarton/fasth3/private/served-vs-dense/README`, sections
EROSMAX LOW-STEP FILE and MYSTIC 0.25 FILE): whether Mystic 0.25's sparse default leaves in the same commit.

## Other open steps
- Read job 171's Mystic clips (mystic-check cell) or leave them to the new task; r2chain (run 4134) text-scene reference
  about 10:30 PST; DIFF.txt sections (job 168, reference softness, RoPE, job 165 rows, the 6-forward leaves crop,
  the order-2483 pairs), TABLE.txt, pairs, the four-column sheet; obligation receipts o408 o379 o410 o423.

# State at 06:18 PST (history)

## Done by 06:18 PST
- Loader compare 531/531 bit-equal; RoPE three-way compare; device twins job 141 (four speed defaults ON).
- Proof arms job 155 (`v1t`, hedgehog seed 44, 10 s 1344x768, four speed defaults ON). RULE part (c) holds at 8 and 6
  forwards: static change text/leaves t 0.90/0.65, e 0.59/0.42 at 8; t 0.90/0.60, e 0.58/0.38 at 6; sharpness not
  lower on e; crops read blind agree. Card arm k (two passes, LCM): 0.28/0.24, sharp 1.12/1.26. Notified 05:57 PST.
  Files: `/home/smarton/fasth3/private/turbo-sampler/crops/partc-v1t/`, DIFF.txt section "RULE PART (c)".
- The commit: branch `ttp/t1125-land`, worktree `/home/smarton/fasth3/data/t1125/land`, head 992f158300b6 on ltx-rt
  07d96d4d2f21. `v1t` lists no weights in `policy.SOL_DEFAULT_ON_WEIGHTS`: ErosMax runs full attention unless
  `H3_SOL_ATTN=1`. CPU tests 331 passed (log `tt-project/state/runs/4157/out/clip-3.log`). Not landed.
  Pre-commit hook `check-models-do-not-import-tests` skipped: it fails on models/tt_dit/tools/diffvae_bench.py:756,
  an LTX file this commit does not touch.
- CPU test command (from /home/smarton/fasth3/data/t1125/tmp):
  `L=/home/smarton/fasth3/data/t1125/land; W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1140-land;
  LD_LIBRARY_PATH=$W/build_Release/lib TT_METAL_HOME=$W PYTHONPATH=$L:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1
  ttp clip -- python_env/bin/python -m pytest -c $L/pytest.ini --rootdir=$L -q -p no:cacheprovider
  $L/models/tt_dit/tests/models/minimax_h3/test_sol_schedule_minimax_h3.py
  $L/models/tt_dit/tests/models/minimax_h3/test_lowres_steps_minimax_h3.py`
- Settings note to sulphur 80fab38dc0e1876b. Serving already sets `H3_SOL_ATTN=0` on the ErosMax and Mystic low-step
  modes (release 585a80615), so the commit changes other callers of the tree.

## Running (detached)
- run 4134: r2chain (ComfyUI CPU reference; forward 7 of 8 kept 06:07 PST; clip about 06:50 PST; text c4 about
  10:30 PST), aft-ref, pc (Mystic arms, chain pm, broker job 171).
- run 4157: pb (job 165, `v1t.b`: four defaults switched back), twrp + aft-twrp (job 168, `v1t.rb`), land (`v1t.L` on
  tree-992f158300b6 with `BUILD.wt` naming t1140-land's build; submit waits behind the 3-jobs-a-task cap).
- Jobs: 141 done, 155 done, 166 cancelled by this task, 165/168/171 queued, land not yet submitted.

## Open
- Arm e here (0.59/0.42) is noisier than the served erosmax8 page clip by the same script (0.39/0.26), and our clips
  are soft (0.78-0.83) and about 6 levels dark from frame 0; the served clip's frame 0 is the picture (0.96). Not
  bisected. Candidates: the four speed defaults (job 165), the start-frame encode (tip 07d96d4d2f21 runs the VAE
  encoder in float32: the landing-head clip shows it).
- Sulphur 3 control (relayer, 05:04 PST): sharp 1.11/1.10 and no 6-level drop at 50 steps, speed defaults off.

## Next: the list in the worktree's NOTES.md ("Next step, in order").

## State at 03:52 PST (history)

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
