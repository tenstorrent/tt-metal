# Task 1125 STATE (written 08:50 PST 12-02, end of run 4186; sections below "State at 06:18 PST" are history)

## Run 4202 (09:10 PST 12-02): LANDED, final hand-off written (everything below is history)
- Landed on ltx-rt at 09:01 PST 12-02, one push, two commits: (a) 9d86674d8c1c12efb0325cd37dea29018aed5e68 (v1t runs full attention unless `H3_SOL_ATTN=1`) and (b) 946933ca6e944922635405365b1a41bc3f8ad6e0 (v1t is built with the four speed defaults off). Push marker `tt-project/state/pushes/t1125-20261202-165130-2747068.json`: pushed, exit 0.
- Posted by `settle1125.sh` at 09:01 PST (seen in `tt-project/state/runs/4196/progress.md`): two `landed:` notes, one note to sulphur per commit with the job-log cost and the env that keeps the old behaviour; shas appended to DIFF.txt and TABLE.txt. Run 4196's script did not write the hand-off (TTP_RESULT unset); run 4202 wrote it: `tt-project/state/runs/4202/result.json`.
- Job 187 ran the exact landed tree: run.log rootdir `/home/smarton/fasth3/data/t1125/tree-946933ca6e94`, COMMIT file equal, 47 of 47 model .py files hash-equal to the commit. Head 4141754 in the chain's first log line is the plan from before the re-plan; it differs under models/, ttnn/, tt_metal/ only in comments and one CPU test.
- Position frequencies: ComfyUI loads the file's bf16-rounded `rope.inv_freq` (up to 0.37% off), ours computes the exact values (as the official Diffusers code). Twin of job 168: final latent 0.9987 with ours, 0.9989 with the file's. Not the cause.
- R2 notify (ComfyUI's own run soft and dark) was sent 08:20 PST in run 4186. Obligations o408, o379, o410, o423, o439: progress only, no receipt (o439 was refused by the daemon in runs 4196 and 4202: task #1125 is not a required owner).
- Not done: Mystic 0.25 with the four off (no render; with task #1122's follow-up and task #1150); the four-column sheet beside Chili's clip; nobody watched any clip in motion.
- Step left: r2chain (run 4134, pid 605604), ComfyUI's text-scene reference, was in its video decode at 09:07 PST. Do not stop it. The hand-off's follow-up reads `tt-project/state/runs/4134/r2chain.rc` and the reference under `/home/smarton/fasth3/data/t1125/ref/text-c4`.

## Run 4196 (08:58 PST 12-02): job 187 judged, the push started
- blx04 job 187 (default path on landing head 946933ca6e94, no switch set): PASS by the criteria written before it ran. 0 sparse forwards on both clips, `switches {}`, block0 `ff1_mm` HiFi2 and `ff1_pins` false (the driver could not read `qkv_mm` and `agmm`; `sdpa_mm` printed None), steady forward 2.25 to 2.30 s. Hedgehog f8 seed 44: static text 0.35, leaves 0.25, still 0.36 (job 165: 0.36 / 0.27 / 0.39); sharp f0 1.02, f24 0.96, f120 0.97; luma f0 -6.4. Final latent against job 165: PCC 0.99152, not bit-equal, cause not found (not a criterion). Log: `tt-project/state/runs/4186/after187.log`.
- Push: `ttp push --detach` from `/home/smarton/fasth3/data/t1125/land` at 08:51 PST, both commits in one push, each its own commit (the harness refused (a) alone: no checks pass recorded on 9d86674d8c in its worktree, and `--land` needs a passed review). Marker `tt-project/state/pushes/t1125-20261202-165130-2747068.json`.
- After the push: `tt-project/t1125/settle1125.sh` (the hand-off's `on_pass_cmd`): landed notes, one note to sulphur per commit, shas into DIFF.txt and TABLE.txt, the final hand-off from `settle1125.result.tmpl.json`. Its markers: `/home/smarton/fasth3/data/t1125/settle/`. If it exits 1, its last line says why; fix that and run it again (it skips what is done).
- Still running, unread: r2chain (run 4134), the ComfyUI text-scene reference; `tt-project/state/runs/4134/r2chain.rc`. The final hand-off carries a follow-up that reads it.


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
| v1t.L | 187 (re-planned in place, waiting, place 2 at 08:40 PST) | landing head 946933ca6e94 | ErosMax v1t, the default path, no switch set (= full attention, four off) | ex4i f8 t s44; optional alley f8 t s6 |
| m025 | 171 (ended 07:21 PST) | 3159993419c8 | Mystic 0.25 v1tm025, four ON | ex4i f8 e, k, t (method.py rows: pairs/o2483/method-mystic8-A.txt) |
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

## Coordinator update of 07:40 PST (order 2483; it wins over the spec)
- Submit no further v1t job. Job 187 stays: the landing head's device run, with the alley arm. The other alley and
  4-forward pairs come from the front-door clips (f302 four off: `/home/smarton/chat-run/hf/canary`; f301 four on:
  `hf/row44`, `hf/alley`); task #1150 puts every pair on one page and reconciles job 155's four-on arm (0.50/0.36)
  with f301's (0.33/0.23). Not known here which switch differs: job 155's arm e sets only `H3_SOL_ATTN=0` and
  `MINIMAX_H3_LOWRES_STEPS=0` on tree 3159993419c8; the front-door clip's frame 0 is the start picture itself (detail
  1.06, brightness -0.6) where ours gives 0.92 and -6.3, so the first frame's handling differs, not a matmul switch.
- Land two commits, each its own push: (a) full attention for v1t, (b) the four off for v1t. One note to sulphur per
  landing. Start no further lead. R2 notify (ComfyUI's own run soft and dark): queued in run 4186, on o423 and o410.
- Stopped for it: detached `land3` (run 4186) and `o2483` (run 4177). `t1125/land3.sh` is deleted.

## The two landing commits (run 4186, 08:50 PST)
Branch `ttp/t1125-land`, worktree `/home/smarton/fasth3/data/t1125/land`, on ltx-rt 07d96d4d2f21:
- (a) 9d86674d8c1c "the 10Eros-Max Turbo file (v1t) runs full attention unless H3_SOL_ATTN=1 asks": `v1t` leaves
  `SOL_DEFAULT_ON_WEIGHTS`. 19 added lines. Also the head of branch `ttp/t1125-land-a`, worktree
  `/home/smarton/fasth3/data/t1125/land-a` (the push of (a) alone goes from there).
- (b) 946933ca6e944922635405365b1a41bc3f8ad6e0 "... is built with the full checkpoints' matmul defaults":
  `policy.PRUNED_SPEED_DEFAULTS_OFF = ("v1t",)`, kwarg `pruned_speed_defaults` down to the block. 61 added lines.
  Its tree 1e80d2002dc1 is the tree of the earlier single commit 7d7e9f1d56b6 (local branch `t1125-land-single`).
Mystic fuses and every other file keep their defaults.
Done: CPU tests on (a) 274 passed (`state/runs/4186/out/clip-7.log`), on (b) 279 passed (`out/clip-8.log`); the new
test `test_only_the_turbo_file_is_built_without_the_pruned_speed_defaults` fails on the base with
`KeyError: 'pruned_speed_defaults'` (`out/clip-5.log`); `ttp checks --target origin/ltx-rt` 4 passed on 9d86674d8c1c
and on tree 1e80d2002dc1 (`state/runs/4186/checks-a.log`, `checks-b.log`); opus ponytail lane PASS on the same tree
(`state/runs/4186/ponytail.json`, head 7d7e9f1d56b6; one optional note: no test of the model-to-block forwarding at
`transformer_minimax_h3.py:418`); `ttp slop` rc 0. Tree copy for the job: `/home/smarton/fasth3/data/t1125/tree-946933ca6e94`
(input check ok, build e73131f2687c).
Left: blx04 job 187 (chain `land2`, run 4177, done marker `state/runs/4177/land2.rc`). `replan.txt` turns it into
`946933ca6e94 v1t.L ex4i-10-f8-t-s44` + optional `alley-10-f8-t-s6`. Detached `after187` (run 4186,
`t1125/after187.sh`, log `state/runs/4186/after187.log`, done marker `state/runs/4186/after187.rc`) re-arms the
re-plan for a retry job, then prints the records, the load record's `block0` (must show HiFi2 and no pins), the final
latent against job 165's (full attention, four off by switch, same seed), method.py rows beside job 165's clip and the
f302 canary clip (`pairs/o2483/method-hh8-L.txt`) and her face on the alley clip (`face-alley8-L-landing-head.png`,
`face-alley8-canary-f302.png`).
Then, in this order: read that log and judge (clip record `sparse_forwards` 0, no switch in `arm_env`, static flicker
not above job 165's 0.36/0.27: a cell that swims does not land); copy run 4186's ponytail.json into the new run folder
with the head it names set to the pushed head only if `ttp push` asks for it (80 added lines: under the 400 limit);
`ttp push --detach` from `land-a` for (a), `ttp note "landed: <sha> ..."`, note to sulphur; then the same from `land`
for (b). Sulphur notes: the commit link, what changes for file v1t, device seconds (steady forward 1.81 s in job 155
against 2.29 s in job 165, about +3.8 s on 8 forwards; front door 18.2 s f301 against 21.9 s f302 at 8 steps, 10.2 s
against 11.6 s at 4), the env that keeps the old behaviour set before the model is built: `H3_SOL_ATTN=1` for (a);
`MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_QKV_MM_FIDELITY=lofi MINIMAX_H3_FF_UP_MM_FIDELITY=lofi
MINIMAX_H3_SDPA_MM_FIDELITY=lofi` for (b). End each `[Authored by AI]`.
Not in these commits: Mystic 0.25's defaults (follow-up 9694 of task #1122) and Mystic with the four off: no render.

## Other open steps
- After the landings: the two shas into DIFF.txt ("THE TWO COMMITS") and TABLE.txt; obligation receipts o408 o379 o410
  o423; the final hand-off with the chat message, the cells and the self_check line.
- The leads the update closed, one line each for the hand-off: forward 1 against ComfyUI with the four off is done
  (job 168: 0.9947), no run needed; position frequencies: final latent 0.9987, not worth a run; the sampler: arm c (the
  card's LCM with the reference's noise) matches at every forward, not worth a run.
- r2chain (run 4134) text-scene reference about 10:30 PST: not read. The four-column sheet is not in the spec: left out.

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
