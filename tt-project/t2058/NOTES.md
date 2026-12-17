# t2058 notes (worker state; not a deliverable)

Task: Parshwa's Sol-Attn stack as he runs it beside our tree, same box (blx04 broker), same cases/seeds/noise.
Updates 01:36/01:40 PST 12-17: baseline = Console's pinned stack (his main is a labelled PROXY until sulphur's
identity arrives); short pilots first (hedgehog ex4 seed 44; cafe/library/doorstep text of t1791; 4 s then 10 s;
seeds 42-44); arms (i) Console proxy with its settings, (ii) our tree with the same Sol settings, (iii) our tree as
served, plus each card's own sparse set-up as a baseline arm; start-noise hash, box, W/chip in each row; no verdict
of mine (ltx-rt-mac owns criteria); no 40 s hunt.

## Done (run 8352)
- His three tt-metal changes are squash-merged in main: 69002 -> 010b044cc425, 69403 -> 233de766cf11,
  69404 -> a1a797985f28. His tree = a1a797985f28 (refs/t2058/* fetched in the root repo). Main tip 4e8301451aac
  also has 346b2cce69d6 (#69841, 12-17, sparse_ring_sdpa runtime rows) - not in my build; list as a difference.
- tt-inference-server change 5712: bare repo /home/smarton/fasth3/data/t2058/tis.git, refs/t2058/pr5712 = 475d609d.
  Serves only Flash FL2VA and Flash Ref2VA. Env: MINIMAX_H3_TOPOLOGY=ring MINIMAX_H3_SOL_ATTN=1
  MINIMAX_H3_SOL_TAU=1.25 MINIMAX_H3_SOL_LENGTH_TENSOR=1 TT_VIDEO_EXPORT_PRESET=superfast MINIMAX_H3_VAE_OUTPUT=yuv420;
  Ref2VA adds MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE=0 MINIMAX_H3_DIT_FSDP=0. Cold boot 2812 s by its own comment.
- His code (models/tt_dit): bench tests/models/minimax_h3/test_bench_flash_minimax_h3.py::test_flash_bench[4x8]
  (Flash only; timed = pipeline() call, mp4 export outside), turbo e2e test_pipeline_turbo_minimax_h3.py
  (HyperFlow: MINIMAX_H3_TURBO_POINT=hyperflow NFE=8, seed 0, first frame only; Sol forces dynamic_length=False,
  trace_denoise=False). Sol defaults sol_attn.py: tau 1.0 (he runs 1.25), K chunk 256, every block and forward
  sparse, sink = all rows before video. 768x1344, 243 frames, 24 fps, Flash sigmas 7 (6 forwards).
- Build of his tree started 01:4x PST: `ttp detach build2058` (key 1494da6f215e ->
  /home/smarton/fasth3/data/builds/1494da6f215e); rc file state/runs/8352/build2058.rc. Our ltx-rt build:
  /home/smarton/fasth3/data/builds/91b739f8f40b (ltx-rt tip 0f426385c2fe).
- Records: our HyperFlow 8 dense text 19.09-20.31 s (t2010 job 220, t2056); Flash dense text 13.95, f+l 14.70
  (t2046 job 257); t2011 Flash sparse arms D 15.423 / N 12.441 / NE 13.940; t1791 (his older tree on a box now gone):
  dense text 14.28-14.51 s, sparse 11.43/12.78 s, flicker 4.2-20.6x.

## Next
1. Kit in this folder: blx04-submit.sh (template copy), driver for his tree (calls his pipeline classes unchanged,
   from outside his tree), driver for ours (pattern of t2056 drive2056.py), job + chain (chain_job).
2. Worktree of a1a797985f28 once the build is done; weights/caches on blx04 for his tree.
3. Pilot job (4 s) first, then 10 s tracker cases. FIRST / ROWS notes. Obligations o1128, o1129 progress every 2 h.

## State at 02:00 PST 12-17 (run 8352, after 6 compactions)
Updates acked: 7083 (one shared matched Sol A/B; Console baseline, his main = proxy until sulphur's identity arrives;
pilots at 4 s first; ltx-rt-mac owns criteria and verdict), 7085 (card's own sparse set-up as one more arm), o1127 (task
2056's; only the blx04 queue is shared).

### Paths
- his tree (unedited archive): /home/smarton/fasth3/data/t2058/tree-a1a797985f28; build key 1494da6f215e ->
  /home/smarton/fasth3/data/builds/1494da6f215e (detached `build2058`; rc tt-project/state/runs/8352/build2058.rc)
- ours: /home/smarton/fasth3/data/t2056/tree-0f426385c2fe, build /home/smarton/fasth3/data/builds/91b739f8f40b,
  cache /home/smarton/fasth3/data/t2003/dit_cache_ref
- his caches (own, cold): /home/smarton/fasth3/data/t2058/dit_his, /home/smarton/fasth3/data/t2058/jit_his
- weights: /home/smarton/models/minimax-h3, /home/smarton/fasth3/data/flash,
  /home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
- cases tt-project/t1762/cases1762t.json (st1 cafe, st2 library, st3 doorstep, ex4 hedgehog; field video_prompt);
  pictures /home/smarton/fasth3/data/exabox/stage-b03u08-1210T085607/ex4-first.png, ex4-last.png
- server change 5712: bare repo /home/smarton/fasth3/data/t2058/tis.git ref refs/t2058/pr5712 (475d609d)

### Facts
- frames 17n+5: 4 s = 107, 10 s = 243. Same seed + shapes + keyframe count => same start noise in both stacks
  (torch.Generator().manual_seed(seed); keyframe draws, then video, then audio). Driver hashes each randn.
- his tree: HyperFlow = turbo.MiniMaxH3HyperFlowPipeline (lora_path, steps 9), Flash = flash pipeline (steps 7,
  flash_path); Sol on via MINIMAX_H3_SOL_ATTN=1, adds dynamic_length=False, trace_denoise=False; `warmup: bool = True`
  kwarg exists (base create_pipeline :1237); no reuse stores; no dense steps/blocks concept (card set-up not expressible).
- he serves (5712, Flash FL2VA/Ref2VA only): MINIMAX_H3_TOPOLOGY=ring MINIMAX_H3_SOL_ATTN=1 MINIMAX_H3_SOL_TAU=1.25
  MINIMAX_H3_SOL_LENGTH_TENSOR=1; Ref2VA adds MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE=0 MINIMAX_H3_DIT_FSDP=0.
- ours: Sol env H3_SOL_ATTN, H3_SOL_TAU, H3_SOL_DENSE_STEPS, H3_SOL_DENSE_LAYERS, H3_SOL_DENSE_BLOCKS; hyperflow preset
  dense_steps=3 sinks=False (policy.py:97); sink has no env key. Served env: MINIMAX_H3_DYNAMIC_LENGTH=0
  MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60.
- card: HyperFlow authors' repo (t772/hyperflow_src/raw: dense_steps=2, dense_layers (0,1), tau 1.0, no sinks) -> ours
  H3_SOL_ATTN=1 H3_SOL_DENSE_STEPS=2. Flash card gives no sparse set-up -> card arm = dense.

### Arms (label: stack model env)
- hfs: his flash  MINIMAX_H3_SOL_ATTN=1 MINIMAX_H3_SOL_TAU=1.25 MINIMAX_H3_SOL_LENGTH_TENSOR=1 MINIMAX_H3_TOPOLOGY=ring
- hfd: his flash  (dense) MINIMAX_H3_TOPOLOGY=ring
- hhs / hhd: his hf, same two
- ofd: ours flash served; ofc: ours flash H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=0 H3_SOL_DENSE_LAYERS=0
- ohd: ours hf served; ohc: ours hf same console-sol env (sink differs: listed); ohk: ours hf card H3_SOL_ATTN=1 H3_SOL_DENSE_STEPS=2
### Plan per arm (tokens <case>-n<frames>-<kind>-s<seed>; kinds t text, i start picture, e first+last)
pilot: st1-n107-t-s41 (warm, untimed), st1/st2/st3-n107-t-s42..44, ex4-n107-i-s41 (warm), ex4-n107-i-s44
tracker: st1-n243-t-s41 (warm), st1-n243-t-s42..44, ex4-n243-e-s41 (warm), ex4-n243-e-s42..44

### Next
write drive2058.py (still an unedited t1791 copy at 02:00), job2058.sh, chain2058.sh, env2058.yaml, blx04-submit.sh;
device-lint; `ttp detach chain2058 --idle-ok "waits on the blx04 broker"`; hand off waiting on the chain.

## State at 02:25 PST 12-17 (run 8352): chain launched

Kit (this folder; copied by the chain to `/home/smarton/fasth3/data/t2058/job/`):
- `drive2058.py`: one driver for both trees (`T2058_STACK=his|ours`, `T2058_MODEL=flash|hf`, plan tokens
  `<case>-n<frames>-<t|i|e>-s<seed>`: t text, i start picture, e first + last). Passes the step count itself
  (forwards + 1), clears kept encodes before every clip, hashes every start-noise tensor, reads AICLK, 1-minute load
  and chip watts (32 hwmon `blackhole`, `power1_input`), writes row json, `results.jsonl`, `setup.jsonl`, mp4 and
  stills at frames 0, 8, 24, 120, last into `/home/smarton/fasth3/private/t2058/<arm>/`.
  A (frames, kind) not yet rendered in the process is cold: a seed-41 clip runs first and is not timed.
- `job2058.sh <arm> <phase> <budget>`: one broker job (exit 0 complete, 7 send again, 6 failed).
  Arms: hfs his Flash Sol (5712's env: tau 1.25, length tensor), hfd his Flash dense, hhs his HyperFlow Sol,
  hhd his HyperFlow dense, ofd ours Flash as served (dense), ofc ours Flash with Console-proxy Sol settings
  (tau 1.25, no dense steps, no dense blocks), ohd ours HyperFlow as served (dense), ohc ours HyperFlow with the
  proxy's settings, ohk ours HyperFlow with the card's set-up (2 dense steps, blocks 0, 1 dense, tau 1.0).
  Phases: p4 = 4 s (107 frames): cafe / library / doorstep text seeds 42-44 + hedgehog ex4 start picture seed 44;
  p10 = 10 s (243 frames): text st1 seeds 42-44 + ex4 first + last seeds 42-44.
- `chain2058.sh`: all p4 jobs, then all p10 jobs, each through `chain_job` and `blx04-submit.sh`; state
  `/home/smarton/fasth3/data/t2058/chain.state`, log `chain.log`, per job line `chain-steps.log`, end `chain.done`.
- `check2058.py`: import check of both trees with no device (passed 02:19 PST).
- Trees (unedited archives): `/home/smarton/fasth3/data/t2058/tree-a1a797985f28` (his: main with 69002, 69403,
  69404; build `/home/smarton/fasth3/data/builds/1494da6f215e`), `tree-0f426385c2fe` (ours, ltx-rt tip; build
  `.../builds/91b739f8f40b`). Caches: `dit_his` (hardlinks of t1642's cache-a, no HyperFlow leaf: built cold, or
  our leaf borrowed at try 3 and labelled), `dit_ours` (hardlinks of t2028's).
- Both stacks cannot share one 600 s job (two trees = two processes, two loads): arms run as adjacent jobs on
  blx04, each with AICLK, load and watts recorded.

Launched 02:22 PST: `ttp detach chain2058` (pid 1771499), first broker job 357 (hfs p4).
Wake check: `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/8352/chain2058.rc`.

Not done yet:
- Read `/home/smarton/sulphur/ltx-server/tt-project/state/runs/36420/console_identity.json` (serving side's
  identity, the request body for the matched cases); Console's own seconds are quoted as Console's, never mixed in.
- Settings table (his tree / 5712 / card / ours) from `setup.jsonl` of each arm + the records above.
- Rows: `python fasth3_ab.py table /home/smarton/fasth3/data/t2058/out/<arm>/results.jsonl`; pair his against ours
  per case and seed (same noise hash), reconcile forwards x s/forward + stages against the whole clip.
- Cells mode-fl2va, mode-ref2va, mode-fl-voice: not in the chain (5712 serves Flash FL2VA and Ref2VA only).
- Scoring only through `harness/bin/fasth3-score`; criteria and verdict are ltx-rt-mac's.
- Every his-stack row: 'proxy; Console's deployed identity unverified'.

## State at 02:45 PST 12-17 (run 8359): contract order, chain relaunched as chain2058b
- ltx-rt-mac's contract (02:22 PST) applied. Chain order now:
  `hfs:p4 ofc:p4 hhd:p10 ofd:p4 hfd:p4 hhs:p10 hfs:p10 ohd:p10 hfd:p10 ofd:p10 ohc:p10 ohk:p10 ofc:p10`.
  p4 = 4 s (107 frames) Flash pilot: hedgehog start picture seed 44, then text st1/st2/st3 seed 42 (seed 41 = cold,
  untimed). p10 = 10 s text + first+last, seeds 42-44. p4x (text seeds 43-44) is in job2058.sh but not in the chain:
  run it only for cases whose pairs tell the arms apart. HyperFlow 4 s pilots: not built (contract: only after Flash).
- Chain: `ttp detach chain2058b` from run 8359; rc `tt-project/state/runs/8359/chain2058b.rc`, log beside it;
  state `/home/smarton/fasth3/data/t2058/chain.state`, `chain.log`, `chain-steps.log`. A relaunch needs a new detach
  name per run and adopts the job recorded in chain.state. Stop an earlier run's chain with `ttp detach --stop <name>`.
- The chain itself sends: a `t2058 blx04 job ...` note and a `ttp progress report result` per job; `FIRST` after
  hhd p10 (his dense HyperFlow against the tracker's 20.1 / 25.0 s); `ROWS` per 10 s arm; `ROWS pilot ...` with the
  pair folder per pilot case as soon as two arms have it.
- Pair folders: `pair2058.py <token>` (through fasth3-cpu) writes `/home/smarton/fasth3/private/t2058/pairs/<token>/`
  (FFV1 lossless frames checked against the row's hash, x264 clips with sound, side-by-side pairs against the
  baseline hfs, grid, stills sheet, manifest.json with prompt, picture and noise hashes, settings, sha256 of each
  file). Checked on synthetic clips (lossless True, pair 2688x816, sound in). Log: `$Q/pair.log`.
- `rows2058.py <arm> <frames>` and `rows2058.py --token <token> <arms>`: the one-line seconds rows of the notes.
- Set-up row of each arm now has `pins` (pipeline class and source file, ttnn file, python, torch, attributes, Sol
  config). Job 357 ran before that: hfs gets its pins with its next job.
- Job 357 (hfs p4 try 1, 02:30-02:40 PST): his tree built its own Flash leaf (95.8 s convert; load 207.3 s), Sol
  config as loaded `tau=1.25, k_chunk=256, dense_prefix_queries=False, band=1, keep_video_reference_dense=True,
  length_tensor=True`; the cold first clip (kernel compiles from nothing) ran into the 560 s pytest limit after the
  video decode (39.6 s cold); no clip row. The broker reset the device after it. job2058.sh now counts such a
  time-limit hit apart (`timeouts-<phase>`, resend, failed after 3) and not as an error.
- Console identity (sulphur run 36420, read only): Console exposes no deployment fields; for HyperFlow and Flash
  nothing is verified (no model id, no render allowed) -> every his-tree row is 'proxy; Console deployed identity
  unverified'. Console LightX2V lone jobs (their own numbers, never mixed with ours): job ~17 s (10 s first+last),
  ~16 s (10 s text); client 19.3-19.5 s and 17.3 s.
- Wake probe: `tt-project/t2058/wake2058.sh <rc file>` passes when the chain ended, a step failed after
  `$Q/woke-mark` was touched, or hhs p10 is through (touch `$Q/woke-first` once that wake has been used).
- yyz2-d26u08 and yyz2-c31u02 are down (02:35 PST): nothing of ours there; no CPU work on yyz2-c21u08 13:00-21:00 PST.

## Next (after the wake)
1. `cat $Q/chain-steps.log; ls $Q/out/*/{complete,failed}-*; tail $Q/pair.log`. A failed step: last 20 log lines and
   first error line of its newest `run-<phase>-*.log`, fix, remove `failed-<phase>`, relaunch the chain (new name).
2. Look at `private/t2058/pairs/<token>/sheet-*.png` and the pair clips; rows by `rows2058.py`; split by
   `fasth3_ab.py table $Q/out/<arm>/results.jsonl`. Reconcile forwards x s/forward + stages with the whole clip.
3. Settings table from each arm's last `setup.jsonl` row (`switches`, `pins`, `sol_config`) + the card + 5712.
4. `touch $Q/woke-first $Q/woke-mark`; if the chain still runs, hand off waiting on `wake2058.sh` again.
5. The message (result.json `message`): seconds per case and arm, his tracker rows reproduced or not, what his Sol
   does that ours does not, the pair folders; no verdict from ratios; cells listed; modes fl2va / ref2va / fl-voice
   as a `continue:` follow-up if not run.

## Run 8372 (03:30-03:55 PST 12-17): same-submit pair job, Console manifest, rows note

State at 03:55 PST
- Chain relaunched as `chain2058c` (`ttp detach`, rc file `tt-project/state/runs/8372/chain2058c.rc`, log beside it; chain2058b was stopped by its
  detach name). It waits at blx04's lint gate behind task 2062's job and another owner's job (`$Q/chain.log`).
- Step order now: `ohc:p10 pair:pt hfs:p10 ofc:p10 ohk:p10 ohd:p10 pair:pe hfd:p10 ofd:p10` (done before: hfs/ofc/ofd/hfd p4, hhd p10, hhs p10).
- New kit: `pairjob2058.sh <pt|pe> <budget>` = one broker job with his HyperFlow Sol (arm `phs<N>`) then ours with his Sol settings
  (arm `poc<N>`), N = the submit's try (1-3), every submit renders both arms again. Phases `pt` (st1 text, seeds 41-44) and `pe` (ex4 first + last).
  Done marker `$Q/pair-<phase>.done` ("try N broker job J arms phsN pocN"), `$Q/out/pair/complete-<phase>` or `failed-<phase>`.
  The chain then sends a `ROWS same submit` note and makes pair folders `private/t2058/pairs/same-submit-<token>`.
- `wake2058.sh <rc>` passes at: pair:pt complete or failed (once; then `touch $Q/woke-pair $Q/woke-mark`), a `failed-*` file newer than
  `$Q/woke-mark`, `$Q/chain.done`, or the chain's rc.

Rows new in this run (not in the chat post of 03:34 PST)
- his HyperFlow Sol, 10 s first + last (ex4), seeds 43, 44: 15.50 / 15.54 s (1.619 s a forward; tracker 18.1). Seed 42: 15.46 s, untimed
  (first clip after the resend, job 377). Stage split: denoising 13.23 s.
- Job 374 (hhs p10 try 1) stopped on his tree's guard at ex4 seed 42: `RuntimeError: 578 of 2016 video conditioning rows changed during
  denoising; the loop's write mask is wrong and the conditioning is not being honoured` (run-p10-1217-032424.log line 1497). Job 377 rendered
  the same clip without it. 1 of 5 first + last Sol HyperFlow calls; cause not established.

Console manifest (read only, `/home/smarton/chat-run/master-1217/console/manifest.json`)
- Model LightX2V: no case matches an arm by model. `hh` = ex4 first + last and `coffee` = st1 text match our 10 s cases in prompt sha256,
  seeds 42-44, 1344x768, 243 frames. Clips copied (hashes equal) to `/home/smarton/fasth3/private/t2058/console-captured/` with `manifest.json`
  (identity fields, the unverified list, Console's single-call seconds: coffee 17.4/17.3/17.3, hh 19.7/19.1/19.1 submit to done; started to
  completed 16-17 s). No 10-at-once batch, no device-complete / video-ready boundaries, no worker count in it. `momo`, `mallow`: not matched.
- Not checked: that Console's ex4 start and end pictures are the files our case uses (Console's first.jpg sha256 809c50a1d4167126...).

Sent
- Rows note to ltx-rt-mac at 03:51 PST by `ttp note --reply 66b2e2f9d47efc9b` (filed as e48347560cd3b4aa): the forward-time finding with no
  verdict, the per-op split proposal (not started without its plan), the new row, the guard observation, the Console binding.
- Obligation progress o1128, o1129 recorded 03:51 PST. Box hours booked for jobs 374 (273 s) and 377 (212 s).

Next step (the wake)
1. `tail $Q/chain-steps.log`; `$PY $D/rows2058.py ohc 243`; `cat $Q/pair-pt.done`; `rows2058.py phs<N> 243`, `rows2058.py poc<N> 243`.
2. `touch $Q/woke-pair $Q/woke-mark`. Post only new rows (the same-submit pair, ohc) in the hand-off `message`; reply to ltx-rt-mac with them.
3. Add the Console captured clips beside the 10 s arms in the pair folders (label 'Console, captured (LightX2V)', another model).
4. Book box hours per job (`tt-project/harness/bin/fasth3-box-hours add blx04 2058 <s> <what>`), obligation progress every 2 h.
5. Final message once `$Q/chain.done`: stage split (`fasth3_ab.py table`), settings table (`setup.jsonl`: switches, pins, sol_config; the
   cards; 5712), reconcile lines, gap to 8.0 s, the plain answers. Not in the chain: a card set-up arm for Flash, the 10-at-once rows, p4x.

## Run 8379 (04:05-04:20 PST 12-17): pair rows, table script, guard pattern, Console clips beside the pairs
- `table2058.py [arm ...]`: one line per arm and case over the timed clips (mean a clip with the per-clip values, forwards x
  s/forward, text + denoise (set-up) + decode + audio, residue, export, load, AICLK, jobs, gap to 8.0 s). rows2058.py gives
  the median; the rows in the user's chat at 03:34 PST were medians. Say which one a number is.
- New rows (single clips, blx04, AICLK 1350, 10 s 1344x768, seeds 42/43/44):
  - same-submit pair, job 384, HyperFlow 8 forwards text: his Sol (phs1) 13.62/13.65/13.95 s, 8 x 1.385, text 0.19 + denoise
    11.40 (set-up 0.32) + decode 2.02 + audio 0.07, load 27-30; ours with his Sol settings (poc1) 13.12/13.12/13.17 s,
    8 x 1.402, text 0.22 + denoise 11.41 (set-up 0.19) + decode 1.43 + audio 0.07, load 44. Denoise equal; 0.5 s in decode.
  - ohc (job 383): text 13.14/13.15/13.14 s; first + last 14.61/14.55/14.52 s, 8 x 1.526, denoise 12.42, decode 1.43.
  - hfs text (job 386): 10.25/10.38/10.30 s, 6 x 1.298, denoise 8.09 (set-up 0.30), decode 1.89; tracker 12.1.
- His guard on first + last with Sol: job 374 (hhs, `578 of 2016 video conditioning rows changed during denoising; the
  loop's write mask is wrong and the conditioning is not being honoured`) and job 386 (hfs, 615 of 2016; log
  out/hfs/run-p10-1217-040523.log line 1290). Both: four text clips of n243 ran before in the same process, s41 first + last
  passed, s42 tripped. Job 377 (hhs resend: text on disk, so the process ran only first + last: warm-up s41, s42, s43, s44)
  passed. His dense arm with text before passed (job 371); ours with his Sol settings with text before passed (job 383).
  Cause not established. The pair's `pe` phase renders only first + last in each process (the order of job 377), so its
  plan was left as it is. hfs.p10.2 is job 388 (submitted 04:11 PST after a live stream held blx04 for 2 min).
- Console captured clips (LightX2V, another model, own noise) copied into pairs/same-submit-st1-n243-t-s42..44 as
  `console-captured-lightx2v-<token>.mp4`, with an `arms["console-captured"]` entry and a `files` entry in each manifest.
- Box hours booked: jobs 383 (272 s), 384 (363 s), 386 (212 s). Not booked yet: 388 and later.
- Notes: ROWS note 04:13 PST; obligation progress o1128, o1129 at 04:13 PST (next due by 06:13 PST); reply to ltx-rt-mac
  filed as 68ca68e30f95fd50. Chat `message` of this run's hand-off holds only the new rows.
- Next (the wake after `$Q/chain.done` or a failed step): `python_env/bin/python tt-project/t2058/table2058.py`; book box
  hours of jobs 388+ from chain-steps.log; make pairs for the 10 s arms that came in (pair2058.py); the final message with
  the settings table (setup.jsonl of each arm, the cards, server change 5712), reconcile lines, gap to 8.0 s, one line per
  arm, plain answers; obligation receipts. Not in the chain: 10-at-once rows (the driver calls the pipelines directly).
- 04:14 PST: job 388 (hfs p10 try 2) exit 0: his Flash Sol first + last 12.17 / 11.97 s (seeds 43, 44; s42 untimed), 6 x 1.521,
  text 0.42 + denoise 9.39 (set-up 0.26) + decode 1.97 + audio 0.07. The process ran only first + last clips and his guard did
  not trip (2 of 2 with that order). Box hours booked (152 s). ofc:p10 is job 390. These rows are in run 8379's chat message.
- Follow-ups to file with the final hand-off (not filed yet): (a) 10-at-once rows of his Sol and ours with his Sol settings
  through the server path (user msg #6996; the driver here calls the pipelines one clip at a time); (b) the cause of his
  guard on first + last with Sol after text clips in the same process (read of his tree, one job that prints which rows
  changed; nothing sent to him).

## Run 8385 (04:50 PST 12-17 on): 10 at once rows, card row split

Update 04:34 PST: rows posted in chat up to 04:27 PST are not posted again; the 10 at once rows run in this task; the card
row is split by forward. Chain chain2058c ended 04:46 PST with every arm and both same-submit pairs complete (jobs 371-398).

- Batch mode (kit commit 922c36b0b699): `drive2058.py` with `T2058_BATCH=10` runs `_run_batch`: one model load, per arm
  (`T2058_BATCH_ARMS=served,hissol`) the Sol keys are set in the process before the calls (our pipeline reads them per
  request, pipeline_minimax_h3.py:4547), one untimed clip (seed 41), then N requests from seed 42 back to back, hash and
  export on one host thread behind; rows `warm`, `clip`, `ready`, `batch` in `out/<arm>/batch.jsonl`. N is lowered to fit
  the job's 570 s (never under 5) and stated. `job2058.sh` arms `bh` (HyperFlow) and `bf` (Flash), phases `bt` (text) and
  `be` (first + last). `b10rows2058.py <arm> <phase>` prints the line per arm beside the single-clip rows (ohd/ohc, ofd/ofc).
- Chain: `T2058_STEPS="bf:bt bh:bt bf:be bh:be" ttp detach chain2058d ...` (run 8385), first job 401 (bf bt) 04:59 PST.
  The chain posts one ROWS note per finished job (`sent-<arm>-<phase>` marks it) and books the box hours.
- His tree at 10 at once: his runner is a one-clip bench test; 'not measured at 10 at once'.
- Card row split (ohk, job 391, means of seeds 42-44): text: forward 1 dense 2.365 s (with 0.13 s set-up), forward 2 dense
  2.236 s, forwards 3-8 sparse 1.517 / 1.503 / 1.507 / 1.504 / 1.498 / 1.501 s (sum 9.030, mean 1.505): 2.365 + 2.236 +
  9.030 = 13.631 s = denoise; + text 0.21 + decode 1.44 + audio 0.07 + rest 0.02 = 15.36 s. First + last: forward 1 dense
  2.759 s (0.13 s set-up), forward 2 dense 2.616 s, forwards 3-8 sparse 1.676 / 1.667 / 1.660 / 1.659 / 1.658 / 1.650 s (sum
  9.970, mean 1.662): 15.345 s = denoise; + text 0.38 + decode 1.44 + audio 0.06 + rest 0.22 = 17.45 s.
- 10 s pair folders of seed 42 (all arms of a model beside the proxy's dense clip): `pairs10-2058.sh` detached as pairs10,
  to `/home/smarton/fasth3/private/t2058/pairs/{hyperflow,flash}-{st1-n243-t-s42,ex4-n243-e-s42}/`.
- Next step: read each batch job (`b10rows2058.py`), check the `sol` field and forward time of each arm (the per-request
  switch), then write result.json with the full table (table2058.py), the settings table, the split and the answers.
- 05:04 PST: job 401 (bf bt, Flash text 10 at once): the per-request Sol switch works on one load (hissol untimed clip
  forward 1.269 s, sol SolSchedule(tau=1.25, dense_steps=0, dense_layers=0, sinks=True, pooled=True); served 2.025 s,
  sol None). Served row: 14.46 s a clip to device end, 14.53 s to last file, single 14.11 s (job 398), gap +0.34 s
  (between calls +0.20). Our HyperFlow preset has sinks=False and no env key for it (policy.py:95-97): arm ohc is his
  tau and all-sparse but without his sink rows; Flash (no preset entry -> SolSchedule()) has sinks=True like his.
  His tree always has the pooled term (sol_attn.py:8), ours pooled=True: same.
- Next: read bh:bt, bf:be, bh:be as the chain ends them (`b10rows2058.py <bh|bf> <bt|be>`; the chain posts ROWS
  itself), then write result.json (message structure: section "Planned message" of the run summary: answers first,
  rows newer than 04:27 PST, line list, settings differences, gap to 8.0 s, guard follow-up).

05:12 PST (run 8385, after the 4th compaction): the hand-off builder is `tt-project/t2058/result8385.py <result.json>
[--status done|waiting]`: the whole chat message, the cells, the follow-ups; the 10 at once lines come from
`b10rows2058.py <arm> <phase> --json`, a missing cell is named "not in". Dry run passes (message 8219 chars, Flash text
rows in). Chain `chain2058d`: job 403 (bh:bt) submitted 05:05 PST, then bf:be, bh:be. Next: when the chain's rc file is
there (`ttp detach --check tt-project/state/runs/8385/chain2058d.rc`), run the builder into `$TTP_RUN_DIR/result.json`,
check each 10 at once line against `grep -a T2058 $Q/out/<arm>/run-<phase>-*.log` (HyperFlow hissol arm: sinks=False),
the rows reply to ltx-rt-mac (`ttp note --reply 66b2e2f9d47efc9b`), obligation receipts o1128 and o1129, tp-commit.

05:16 PST (run 8385, hand-off `waiting`): job 403 read (HyperFlow text, 10 requests an arm): as served 20.13 s a clip to
device end (single 19.87), his Sol settings 13.45 s (single 13.14), sol on the warm row sinks=False (the listed
difference), frames equal 3 of 3; ROWS sent by the chain (`sent-bh-bt`). ROWS note with the card split sent by me. Rows
reply to ltx-rt-mac filed 958a72a65164c9a5 (single-clip table, per-request switch, sinks, dense forward gap, 10 at once
text rows): no second reply needed unless first + last changes a fact. Job 404 (bf:be) submitted 05:13:32 PST, bh:be
after it; the chain posts their ROWS itself and ends about 05:30 PST. result.json of run 8385 = waiting, with the full
message (answers, new rows, text rows of 10 at once). Next run: `ttp detach --check .../runs/8385/chain2058d.rc` passed
-> `python_env/bin/python tt-project/t2058/b10rows2058.py bf be` and `bh be` (check n, sol, frames equal; a failed job:
last 20 log lines of `$Q/out/<arm>/run-be-*.log`, first error line), then
`python_env/bin/python tt-project/t2058/result8385.py $TTP_RUN_DIR/result.json` (`--final` if the wake's update says
the answer of run 8385 is in the chat: then only the first + last rows go out), `ttp obligation receipt o1128` and
`o1129`, tp-commit, `tp-commit --check`. Obligation progress last recorded 05:12 PST (next by 07:12 PST).

## Run 8390 (05:29 PST 12-17 on): final hand-off, 15 cells, modes read

All jobs are read, nothing runs, no device job is left. Job 405 (HyperFlow first + last, 10 at once; the driver lowered
N to 9 an arm to fit the job's 570 s): as served 23.54 s a clip to device end / 23.62 s to the last file (single 23.25),
his Sol settings 14.79 / 14.87 (single 14.56), frames equal 3 of 3.

The hand-off hook needs all 15 cells of the spec's `cells:` line: the eight his / ours cells, card-sparse-baseline,
pilot-hedgehog, pilot-text3, ours-console-settings, mode-fl2va, mode-ref2va, mode-fl-voice.
`python_env/bin/python tt-project/t2058/final8390.py $TTP_RUN_DIR/result.json` (run after `result8385.py`) writes them,
the box and W a chip per row (grouped by clip length, so the 4 s pilot rows do not mix in) and the answer-first message
(9,060 chars: answers, one line per arm, the job 405 rows, 10 at once table, gap, modes, box and power, settings, pilot
folders, open guard, renders).

Modes, read from source (no run): FL2VA supported by the proxy and measured (every first + last row has its sound).
Ref2VA supported by the proxy (picture, video, sound references; 5712 serves it for Flash with
MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE=0 MINIMAX_H3_DIT_FSDP=0), not measured beside ours: drive2058.py has no reference
case and 5712's comment gives a 2812 s cold boot. First + last with a voice: unsupported in the proxy's tree (its
pipeline refuses keyframes with references at pipeline_minimax_h3.py:1525 and 1720, and its references.py has no
anchored reference picture; ours has, references.py:162-165). The two unmeasured modes are the `continue:` follow-up
of result.json.

Next step if this run dies before the hand-off: rerun `result8385.py --final` then `final8390.py` on the new run's
result.json, `ttp obligation receipt o1128` and `o1129`, `tp-commit --check`.

## Task 2064 (continues the modes part: Flash references and first + last with a voice), started 05:47 PST 12-17

State at 06:10 PST: kit written, nothing sent to the device yet.
- Arms (out dirs `$Q/out/<arm>`): `hvs` = the proxy with server change 5712's six switches (ring, SOL_ATTN=1, TAU=1.25,
  LENGTH_TENSOR=1, KEEP_REFERENCE_DENSE=0, DIT_FSDP=0), `ovc` = ours with H3_SOL_ATTN=1 H3_SOL_TAU=1.25
  H3_SOL_DENSE_STEPS=0 H3_SOL_DENSE_LAYERS=0, `ovd` = ours as served.
- Phases of job2058.sh: `vr` picture references (ref2va weights, kind r: first.png and last.png as two plain picture
  references), `vv` first + last with a voice (ours only; kind v: both pictures anchored plus voice.wav), `vt` the text
  twin (t2va weights), `vb` the text twin and the first + last twin. `hvs vv` is refused with the word "unsupported".
- Scene `vo`: /home/smarton/fasth3/data/flash-voice-authors/in/voice (first.png, last.png, voice.wav, prompt.txt; the
  voice set of tasks 1808 and 2003), cases2064.json. Tokens `vo-n243-<kind>-s41..44`, seed 41 untimed.
- drive2058.py: T2058_TASK (t2va or ref2va) picks the weights subfolder and the pipeline task; kinds r and v pass
  `references=`; T2058_VOICE names the wav.
- chain2064.sh: steps `ovc:vr ovd:vr ovc:vv ovd:vv hvs:vr hvs:vt ovc:vb ovd:vb`, ours up to 6 jobs a step, the proxy up
  to 14 (cold ref2va build, 2812 s by change 5712's comment), each job 570 s in a 600 s broker limit. State
  `$Q/chain2064.state`, steps `$Q/chain2064-steps.log`, done marker `$Q/chain2064.done`, pid `$Q/chain2064.pid`.
- rows2064.py: `--arm ARM`, `--table`, `--json` (split: forwards + denoise set-up + encodes + decodes + residue; the cost
  over the plain twin; start noise the same across arms or not; the proxy's first + last with a voice = unsupported).
- Correction to the paths above: there is no `$Q/jit_his` folder; the kernel cache is in the default place and persists.

06:05 PST: no-device check passed on both trees (check2064.py: the proxy's MiniMaxH3Reference has fields image, video,
fps, audio, sample_rate and refuses `anchor`; ours has `anchor`; both Flash calls pass `references` on to the base
pipeline; ref2va weights on disk; voice.wav reads as 2 x 204000 at 32 kHz). Our ref2va leaf is a copy of task 2003's
(`$Q/dit_ours/minimax-h3/transformer_ref_resident_adaln_flash_ref2va_bf16_223c9f59da32`, 37 GiB). Chain launched
detached at 06:05 PST (run 8395, `ttp detach chain2064`; first broker job 410 = ovc vr try 1).

Next step (the wake): `tail $Q/chain2064-steps.log`; when `$Q/chain2064.done` exists run
`python_env/bin/python tt-project/t2058/rows2064.py --table` (and `--json`), check the sparse log lines and forward
seconds of the `ovc` reference rows (did H3_SOL_ATTN=1 run sparse on a reference job?), the start-noise line, the pair
folders under /home/smarton/fasth3/private/t2058/pairs/vo-n243-*, then write the answer with the gap to 8.0 s (3.7 s
standing) and the ab-check line. A step that failed: read its `$Q/out/<arm>/run-<phase>-*.log` (last 20 lines, first
error line) before naming a cause; relaunch the chain with T2064_STEPS for what is left (remove `failed-<phase>` first).
Obligation o1130: progress per job is reported by the chain; receipt only when the rows exist and are checked.

### Task 2064, 06:15 PST 12-17: first row in, rows2064.py reads the attention line from the job's log

- Broker job 410 (`ovc vr`, one try, exit 0): ours with the proxy's Sol settings, picture references, 13.47 s a clip
  (13.48, 13.47, 13.44) = 6 x 1.856 s a forward; 11.14 forwards + 0.13 set-up + 0.40 text encode + 0.23 reference
  encode + 0.06 sound decode + 1.42 picture decode + 0.10 residue; 144.7 W a chip, blx04, host load 48, 77510 tokens.
  Its log line: `attention: Sol-Attn (tau 1.25, dense steps 0, dense layers 0, 9728 rows/device, logical 77510,
  sink 4934)`: Sol is on, with the 4934 reference tokens in the sink.
- `sol_lines` of a clip row is 0 on our tree for sparse rows too (task 2058's `ofc` text row: 0 lines at 1.266 s a
  forward), so it says nothing. rows2064.py now prints the job log's own line (`attention:` on ours, the Sol config of
  the load line on the proxy). The chain's copy in `$Q/job` was replaced by rename.
- At 06:08 PST the next submit (`ovd vr`) was refused once: "blx04 held by a live stream". The chain tries again every
  30 s by itself (up to 600 tries); nothing to do.
- Next step unchanged: when `$Q/chain2064.done` exists, `rows2064.py --table` and `--json`, then the answer.

### Task 2064, 07:55 PST 12-17 (run 8410): all single-clip rows in; the two 10 at once jobs sent

Single clips (blx04, 1350 MHz, Flash 6 forwards, 10 s 1344x768, seeds 42-44, same start noise across arms, each job one
try and exit 0; host load 37-64 on every row: not clean-host rows). `rows2064.py --table` prints them.

| arm | mode | job | s a clip (42, 43, 44) | s a forward | forwards + set-up + text + ref/picture encode + sound + decode + residue | W a chip | load |
|---|---|---|---|---|---|---|---|
| proxy (hvs) | picture references | 418 | 13.92 (13.76, 14.12, 13.92) | 1.660 | 9.96 + 1.04 + 0.48 + 0.18 + 0.07 + 2.12 + 0.07 | 137.1 | 49-51 |
| proxy (hvs) | first + last with a voice | - | unsupported (pipeline_minimax_h3.py:1525 and 1720) | | | | |
| proxy (hvs) | text | 420 | 10.26 (10.11, 10.31, 10.26) | 1.307 | 7.84 + 0.27 + 0.18 + 0 + 0.06 + 1.84 + 0.07 | 145.0 | 61-64 |
| ours, proxy's Sol (ovc) | picture references | 410 | 13.47 (13.48, 13.47, 13.44) | 1.856 | 11.14 + 0.13 + 0.40 + 0.23 + 0.06 + 1.42 + 0.10 | 144.7 | 47-48 |
| ours, proxy's Sol (ovc) | first + last with a voice | 414 | 12.99 (12.99, 12.95, 13.01) | 1.664 | 9.98 + 0.16 + 0.42 + 0.91 + 0.07 + 1.42 + 0.02 | 151.4 | 57-61 |
| ours, proxy's Sol (ovc) | text | 422 | 9.49 (9.49, 9.61, 9.45) | 1.266 | 7.60 + 0.16 + 0.21 + 0 + 0.07 + 1.43 + 0.01 | 157.1 | 48-51 |
| ours, proxy's Sol (ovc) | first + last | 422 | 11.19 (11.19, 11.19, 11.20) | 1.492 | 8.95 + 0.15 + 0.39 + 0.19 + 0.07 + 1.42 + 0.01 | 148.2 | 48-51 |
| ours as served (ovd) | picture references | 413 | 17.27 (17.17, 17.31, 17.27) | 2.488 | 14.93 + 0.12 + 0.41 + 0.23 + 0.06 + 1.42 + 0.10 | 161.0 | 52-55 |
| ours as served (ovd) | first + last with a voice | 415 | 17.18 (17.20, 17.18, 17.18) | 2.362 | 14.17 + 0.15 + 0.44 + 0.92 + 0.07 + 1.43 + 0.02 | 160.1 | 41-43 |
| ours as served (ovd) | text | 425 | 14.16 (14.15, 14.16, 14.18) | 2.054 | 12.32 + 0.11 + 0.21 + 0 + 0.07 + 1.43 + 0.01 | 157.7 | 37-42 |
| ours as served (ovd) | first + last | 425 | 15.16 (15.15, 15.16, 15.16) | 2.157 | 12.94 + 0.13 + 0.39 + 0.19 + 0.07 + 1.43 + 0.01 | 157.5 | 44-47 |

- Every proxy row is "proxy; Console deployed identity unverified". Console itself: not measured.
- Tokens: references 77510 logical (the proxy pads to 90368 rows, ours to 77824 with 4934 reference tokens in the
  sink); first + last with a voice 78025 logical, 5449 in the sink, padded 79872; text 73462 (proxy 76800, ours 73728).
- Reads, no verdict: on picture references ours with the proxy's Sol settings is 0.45 s a clip under the proxy, though
  our forward is 0.196 s longer (1.18 s a clip; cause not isolated); the proxy's other stages are 1.62 s longer (set-up
  1.04 against 0.13, decode 2.12 against 1.42, text encode 0.48 against 0.40). Over the text twin: proxy +3.66 s, ours
  Sol +3.98 s, ours served +3.11 s. First + last with a voice over its first + last twin: Sol +1.80 s, served +2.02 s.
- Gap to 8.0 s: ours Sol references 5.5 s, ours Sol first + last with a voice 5.0 s, served 9.3 and 9.2 s, the proxy
  on references 5.9 s.
- ab-check: stage splits only, no profiler bucket. Against task 2058's rows of the same stages on its scenes: ours
  served text 14.11 (job 398) against 14.16 here; ours Sol text 9.5 against 9.49; first + last 15.2 / 11.2 against
  15.16 / 11.19. They agree.
- rows2064.py quirk: the `ovc` text row (job 422) prints the attention line of the same job's first + last clip
  ("logical 77510, sink 4934"); its own tokens are 73462.
- Pair folders: /home/smarton/fasth3/private/t2058/pairs/vo-n243-{r,t,v,e}-s{42,43,44} (12 folders; r and t hold hvs,
  ovc, ovd; v and e hold ovd, ovc; same_noise True, lossless True).

10 at once on the two reference modes (the coordinator's updates of 06:20 and 07:51 PST): kit change e98b14de91bf
(job phases `br` picture references and `bw` first + last with a voice on arm `bf`; drive2058.py's `_run_batch` builds
`references` like `_clip`; b10rows2058.py reads `bf br` and `bf bw`). Chain `chain2064b` (detached, run 8410, pid
2189071, `T2064_STEPS="bf:br bf:bw"`): log `tt-project/state/runs/8410/chain2064b.log`, rc `.../chain2064b.rc`. First
broker job 427 (`bf br` try 1) submitted 07:53 PST; `bf bw` follows. Sub-arms `served` and `hissol` in one job on one
model load, one untimed clip, then N requests back to back from seed 42 (N = 10 unless the driver lowers it to fit
570 s). The proxy at 10 at once stays "not measured" (its runner is a one-clip test, task 2058's record).

Next step: when `chain2064b.rc` exists: `python_env/bin/python tt-project/t2058/b10rows2058.py bf br` and `... bf bw`
(and `--json`), check them against `grep -a "^T2058" $Q/out/bf/run-br-*.log` / `run-bw-*.log`, then the hand-off
(message = the full answer; no_push; `ttp obligation receipt o1130`). A failed step: last 20 lines and first error line
of its run log first.

### Task 2064, 08:10 PST 12-17 (run 8410): the two 10 at once jobs read; hand-off

Chain `chain2064b` ended rc 0 at 08:08 PST (jobs 427 and 428, one try each, exit 0, 10 requests an arm, seeds 42-51,
both arms on one model load, blx04, 1350 MHz). `b10rows2058.py bf br` / `bf bw` print the rows; they match the jobs'
own `T2058 BATCH` lines. W a chip = median of the 10 clips' `power_denoise.w_chip_mean` in `$Q/out/bf/batch.jsonl`.

| mode | arm | job | s a clip to device end | to last file | single clip (job) | gap: text + picture encode + denoise + between calls | s a forward | W a chip | load |
|---|---|---|---|---|---|---|---|---|---|
| picture references | as served | 427 | 17.61 | 17.69 | 17.25 (413) | +0.36: +0.15 -0.05 +0.05 +0.21 | 2.493 | 156.6 | 56 |
| picture references | proxy's Sol | 427 | 13.77 | 13.85 | 13.46 (410) | +0.31: +0.12 -0.04 +0.02 +0.21 | 1.855 | 139.9 | 47 |
| first + last with a voice | as served | 428 | 17.50 | 17.58 | 17.19 (415) | +0.31: +0.10 -0.04 +0.06 +0.21 | 2.371 | 159.5 | 51 |
| first + last with a voice | proxy's Sol | 428 | 13.32 | 13.41 | 12.98 (414) | +0.34: +0.16 -0.05 +0.03 +0.21 | 1.665 | 154.1 | 46 |

- The reader's single clip is the mean of the three clips (17.25, 13.46, 17.19, 12.98); the tables above give the
  median (17.27, 13.47, 17.18, 12.99).
- Frames equal to the single clips of the same seeds: 3 of 3 on all four rows. `sol` is None on the served arm and
  SolSchedule(tau=1.25, dense_steps=0, dense_layers=0, sinks=True) on the other.
- The proxy at 10 at once: not measured (its runner is a one-clip test).
- ab-check: task 2058's 10 at once on Flash text (job 401) had +0.34 / +0.31 s over the single clip, +0.20 between
  calls; here +0.36 / +0.31 and +0.31 / +0.34, +0.21 between calls. They agree.
- Nothing is left to run. The answer is the `message` of run 8410's result.json.
