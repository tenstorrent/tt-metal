# Task 2029 notes (N-E4 arm of the Flash sparse schedule; the dense-block key)

Run 8204, started 17:19 PST 12-16. Times PST.

## State
- 17:29 kit in `tt-project/t2029/` (root commit 915f6d1b8db5): `drive2029.py` = task 2011's driver
  (sha c04127df...) plus only the N-E4 edge set (sha f5ea2da30bed...), `job2029.sh`, `chain2029.sh`,
  `precheck2029.py` (no-device plan check: OK).
- 17:29 chain `t2029-ne4` detached (log and rc in the run folder 8204): stage `ne4`, cells
  `D:52 NE4:52 D:52 NE4:52 D:52 NE4:52` on task 2011's tree (worktrees/t2011 at c24324150f4f, build 91b739f8f40b).
  Data: `/home/smarton/fasth3/data/t2029/out-ne4/` (`<arm>/results.jsonl`, `<arm>/s52/frames.yuv`, `renders.jsonl`).
  First render of each arm is cold, the later two are warm (timing rows). Same frames_sha across an arm's renders =
  repeatable.
- Wait probe: `ttp detach --check .../state/runs/8204/t2029-ne4.rc`; done file
  `/home/smarton/fasth3/data/t2029/chain-ne4.done`.

- 17:44 key commit e862a0d7cc22 on this branch (`H3_SOL_DENSE_BLOCKS`, policy.py `SolSchedule.dense_blocks`,
  transformer `set_sol_request(dense_blocks=)`, pipeline arming; 81 added lines; test file: 290 passed against build
  91b739f8f40b). Commits that touch `models/` need `SKIP=check-models-do-not-import-tests` (the hook fails on an LTX
  file already on ltx-rt, `models/tt_dit/tools/diffvae_bench.py:756`; LTX stop: not ours to touch). Say so in hand-off.
- 17:46 the ne4 chain still waits: a live realtime stream holds blx04 (it retries by itself every 15 s).
- Preset decision: second commit B: `SOL_PRESETS["hyperflow-flash"] = SolSchedule(tau=1.25, dense_layers=0,
  dense_blocks=(0,1,2,3,45,46,47,48))` (dense_steps default 2 = forwards 1-2 dense, 3-6 sparse), not in
  `SOL_DEFAULT_ON`; `MiniMaxH3FlashPipeline._sol_preset` returns it (pattern: Turbo's override). Flash with
  `H3_SOL_ATTN=1` then runs the preset; without it dense as today. One small test.
- Device plan after the ne4 chain (one FastH3 job at a time on blx04): frozen detached worktree at the key commit
  (`/home/smarton/fasth3/data/t2029/tree-key`), cells N:52 key unset (table + picture keys = task 2011 job 236 N:52),
  K:52 = arm env + `H3_SOL_DENSE_BLOCKS=0,1,2,3,45,46,47,48` with no driver override (table = step 1's NE4 table),
  P:52 at commit B with `H3_SOL_ATTN=1` only. Needs a second kit commit (own driver copy for the key arms).
- 17:52 commit B cdcdbb73a174 on this branch: preset `SOL_PRESETS["hyperflow-flash"]`, `SOL_PRESET_TASK` ref2va,
  `MiniMaxH3FlashPipeline._sol_preset` (ref2va only), one parametrized test; 399 pass in the two test files; 108
  added lines in models/ over both code commits. Not in `SOL_DEFAULT_ON`. It lands only where the arm passes every
  line (charter exception 6921); else it stays on the branch and a follow-up names it. TODO: its policy.py comment
  says "all blocks sparse" flickered 1.13x: arm N kept blocks 0, 1, 47, 48 dense; correct before landing.
- 17:53 ne4 chain still waits on blx04 (users' streams). results.jsonl fields (task 2011): wall_s, frames_sha,
  accepted, aiclk, load1, table, expected, cold, instrumented, audio_sha. Job 236: D:52 frames_sha 6861e59100e75c7e,
  N:52 213c4a7522cb1a37, wall 15.423 / 12.441.
- Key stage plan: second driver `drive2029k.py` = drive2029.py + arm K (`H3_SOL_DENSE_BLOCKS=0,1,2,3,45,46,47,48`,
  no driver override; key added to SOL_KEYS), frozen tree `/home/smarton/fasth3/data/t2029/tree-key` at e862a0d7cc22,
  `MINIMAX_H3_FLASH_VOICE_OWN_LENGTH=1`, cells `D:52 N:52 K:52`: N:52 (key unset) table + frames_sha = job 236's
  N:52 shows unset changes nothing; K:52 table = step 1's NE4 table. Runs after `chain-ne4.done` (one job at a time).
- Order 6938 (hold the st10p4 landing) is for task 1971/2030: nothing changed here for it.

## Next
1. Rows: `T2011_OUT=/home/smarton/fasth3/data/t2029/out-ne4 T2011_PRIV=<ne4 folder with task 2011's frozen
   masks-s52.json/.npz copied in> fasth3-cpu python tt-project/t2011/analyze2011.py rows 52 NE4` (measure unchanged).
   Compare D frames_sha with job 236's D:52 (`/home/smarton/fasth3/data/t2011/out/D/results.jsonl`).
   Post `ROWS flash ne4 seed 52 ...`; `bin/fasth3-box-hours add blx04 2029 <s> <what>`.
2. Key `H3_SOL_DENSE_BLOCKS` on this branch (policy.py SolSchedule.dense_blocks, transformer set_sol_request,
   pipeline arming), Flash preset off by default, one no-device test. Key jobs run this worktree against build
   91b739f8f40b with `MINIMAX_H3_FLASH_VOICE_OWN_LENGTH=1` (tip commit 191d04a6c5d2 pads the voice; task 2011's
   tree did not), so task 2011's frozen masks stay valid.
3. On a seed-52 pass: seeds 42, 51, 53 through the key with dense twins; VBench (fasth3-score), blind look incl.
   frames 1-23, pairs in `/home/smarton/fasth3/private/flash-sparse-schedule/ne4/`.
4. Land the key via a `-land` branch and `ttp push`; reply `ttp note --reply c1160b8b60610d7d` with a status label.

## Task 2011's call ledger (renders.jsonl, 10 full renders)
pilot job 228: D:42 49.24 s (cold), M234:42 38.15, N:42 27.75, NE:42 13.82; held job 236: D:51 43.91 (cold),
N:51 13.19, NE:51 13.87, D:52 15.42, N:52 12.44, NE:52 13.94.

## State at 18:22 PST (run 8204 hands off here; 8 compactions)
- Step 1 DONE: blx04 broker job 257 (18:12-18:15 PST), cells D:52 NE4:52 x3. **N-E4 seed 52 MISSES**: static_bg frames
  1-23 x1.132 (line 1.10; N x1.128, NE x1.110), 1-242 x1.028*, 24-242 x1.010*, last48 x0.973* (* floor). Lamps 1-23
  x1.283 / x1.200, detail last48 x1.26, luma +0.27 grey, PSNR-Y 29.39. Warm seconds: D 15.399 / 15.418, NE4 12.730 /
  12.744 (2.67 s saved); cold D 43.89, first-sparse NE4 13.53; aiclk 1350 start, 1231-1268 end; load1 56-68.
  Table observed = planned (all 6 renders accepted); D frames_sha 6861e59100e75c7e = job 236's D:52; NE4
  d78d2048912a5a60 (same on 3 renders). Rows: `/home/smarton/fasth3/private/flash-sparse-schedule/ne4/rows-NE4-s52.json`
  (frozen masks copied in, npz sha c3cdc3524494be35). Data: `/home/smarton/fasth3/data/t2029/out-ne4/`.
- ROWS note posted 18:16 PST; box hours added; obligation o1100 progress recorded.
- Step 5 DONE: reply to ltx-rt-mac filed as note **59b10e368e60e452** (`--reply c1160b8b60610d7d`, status: done, a miss;
  text in run folder 8204 `reply-ne4.txt`). It says one seed-52 job through the key is still to come.
- Lane (18:09 order, withdrawn 18:14): my weights copy stopped by pid, `.part` folder removed, nothing left there.
  Lane would need weights 26.0 GiB + ref2va leaf 37.3 GiB; copy rate about 1 MB/s.
- Kit fault fixed: scripts in `tt-project/t2029/` are executable (root commit 4a4f6fe170c2).
- Code head f543bd5433b5 (comment fix of the preset). Ponytail lane: verdict pass on f543bd5433b5
  (`state/runs/8204/ponytail.json`), three nits open:
  1. test_sol_schedule_minimax_h3.py:557-558: the out-of-range check (`"0,49"`) sits in a test that runs 5 times:
     move the two lines into `test_only_the_named_blocks_stay_dense` (key commit).
  2. policy.py:72: a docstring line of 151 characters: wrap after "the rest route with threshold `tau`." (key commit).
  3. policy.py:104: write `dense_steps=2` in the `hyperflow-flash` preset as `10eros-max` does (preset commit).
- `ttp checks --tests ... --base origin/ltx-rt` cannot run this test file (checks env lacks the build's PYTHONPATH:
  "NOT proven", base fail, head fail). Prove by hand: head's test file on a tree at 82482c13efa1 fails the two new
  tests; on the head 399 pass (build 91b739f8f40b).
- Orders 6938 (st10p4 hold) and 6956 (HyperFlow 8 arms, task 2019/2032): nothing changed here for them.

## Left (the `continue:` follow-up)
1. Pairs of seed 52 for the miss (dense left, N-E4 right, labelled, about 1280 px) and stills of frames 1-23 into
   `/home/smarton/fasth3/private/flash-sparse-schedule/ne4/`: `T2011_OUT=/home/smarton/fasth3/data/t2029/out-ne4
   T2011_PRIV=<that folder> fasth3-cpu python_env/bin/python tt-project/t2011/analyze2011.py side|stills ...` (read its
   usage first). Optional: imaging quality of D and NE4 seed 52 through `fasth3-score`.
2. Fix nits 1-2 on the key commit (a new small commit), nit 3 on the preset.
3. Key stage on blx04 (one job): frozen worktree at the key head `/home/smarton/fasth3/data/t2029/tree-key`, build
   91b739f8f40b, `MINIMAX_H3_FLASH_VOICE_OWN_LENGTH=1`, driver `drive2029k.py` = drive2029.py + arm
   `"K": ({**SPARSE, "H3_SOL_SPARSE_STEPS_JOB": "3-6", "H3_SOL_DENSE_BLOCKS": "0,1,2,3,45,46,47,48"}, False, (2,3,4,5))`
   with the key in SOL_KEYS and no driver override; cells `D:52 N:52 K:52`. Pass: D and N frames_sha = job 236's
   (6861e59100e75c7e, 213c4a7522cb1a37) and tables equal (unset changes nothing); K table = NE4's table of job 257
   (and K frames_sha should equal d78d2048912a5a60). job2029.sh needs a per-stage W, DRV and extra env.
4. Land the key alone (e862a0d7cc22 + nit fix) via a `-land` branch from origin/ltx-rt and `ttp push --detach`;
   `ttp note "landed: <sha> ..."`. The preset (cdcdbb73a174, f543bd5433b5) does NOT land: the arm misses.
5. `CELL flash-ne4: misses static background frames 1-23 on seed 52 (x1.132 against 1.10)`; plain `ttp checks
   --target origin/ltx-rt`; `tp-commit --check`; obligation o1100 receipt.

## State at 18:50 PST 12-16 (run 8231)

Done in this run:
- Land branch `ttp/t2029-sol-sparse-attention-on-ltx-rt-a-key-tha-land` = origin/ltx-rt 44077ab2fda3 + one commit
  46d172a0a88f (e862a0d7cc22 + e76f456af94c squashed, the key only, 83 added lines). The preset commits
  (cdcdbb73a174, f543bd5433b5, 990423e8a34c) stay on the task branch only: N-E4 misses seed 52.
- Key device check, blx04 broker job 262 (129 s, exit 0), on a frozen tree of 46d172a0a88f
  (`/home/smarton/fasth3/data/t2029/tree-key`, build 91b739f8f40b), cells D:52 N:52 K:52:
  - key-unset-equal: D frames 6861e59100e75c7e, N 213c4a7522cb1a37, sound and tables equal to task 2011's job 236.
  - key-s52-table: K (H3_SOL_DENSE_BLOCKS=0,1,2,3,45,46,47,48, no driver override) has job 257's N-E4 table and
    frames d78d2048912a5a60, the same as the driver-override clip.
  Rows: `/home/smarton/fasth3/data/t2029/out-key/{D,N,K}/results.jsonl`.
- CPU test: 290 passed on the head; the head's test file fails at collection on origin/ltx-rt (no
  SOL_DENSE_BLOCKS_ENV); `-k "named_blocks_stay_dense or bad_dense_blocks_value"`: 6 passed.
- Ponytail lane (opus subagent): pass, no block. Two notes: a bad key value is not read while Sol-Attn is off
  (as H3_SOL_DENSE_LAYERS), and no test of the trace release on a key change (generic schedule compare, as tau).
- `ttp slop --diff origin/ltx-rt..HEAD`: nothing counted.
- Pairs, difference videos and 23 stills of the miss: `/home/smarton/fasth3/private/flash-sparse-schedule/ne4/`
  (tool: tt-project/t2029/pairdiff2029.py, tp-commit 6860dbc55dac). ROWS note posted 18:45 PST.
- Imaging quality (fasth3-score, Beanfield host): D 0.7052, N-E4 0.6981 (0.0071 under dense: a miss).
- Reply on ltx-rt-mac's thread: note 6ce2ad087397df45 (the key's render call, the imaging quality numbers).
- Machine change #11250 (blx04, the data folder, 7 d). tp-commits 488e30403819, 6860dbc55dac on the root.
- Order 6976 (task 2035 first on the device): job 262 was already running; nothing changed, nothing killed.

Landing (the worktree stays on the land branch until the push has started):
- `ttp push --detach` refuses until `ttp checks` passed on 46d172a0a88f in this worktree. The first try waited on
  a live stream on blx04 and on the spill hosts (yyz2-c31u02: no ssh banner; yyz2-d26u08: no checks stage).
  Checks started 18:46 PST: `ttp checks --result /home/smarton/fasth3/tt-metal/tt-project/state/runs/8231`.
- Next: on a pass, `ttp push --detach` in the worktree on the land branch, then its `--result` probe. If ltx-rt
  moved and the push rebased, the landed sha differs from 46d172a0a88f: use the sha the probe prints.
- After the landing: `tt-project/t2029/after-land.sh <landed sha>` (the `landed:` note, the note to sulphur, the
  receipt of o1100), then `git switch ttp/t2029-sol-sparse-attention-on-ltx-rt-a-key-tha` and the final hand-off
  with `no_push` naming the landed commit.

## Landed 18:50 PST 12-16 (run 8231): the task is finished
- `ttp checks --target origin/ltx-rt` passed on 46d172a0a88f (4 checks, the 2 added tests 5 times each; run on blx04:
  yyz2-c31u02 over its load line, yyz2-d26u08 not taken by its pre-run hook). `ttp push --detach` at 18:48 PST:
  **pushed 46d172a0a88f47d57f604835bc21345568ed8bb5 to origin/ltx-rt** (no rebase; ltx-rt was still 44077ab2fda3).
- `tt-project/t2029/after-land.sh 46d172a0a88f...` (root tp-commit fd7537ba8a10) posted the `landed:` note, the note
  to sulphur (54acfaabda273961: nothing to do, the key is off unless set, served tree 82482c13efa1 lacks it) and the
  receipt of o1100. Marker: `/home/smarton/fasth3/data/t2029/after-land.done`.
- Not landed, on this branch only: the Flash preset (cdcdbb73a174, f543bd5433b5, 990423e8a34c). Follow-up in the
  hand-off: default-on (add 'hyperflow-flash' to SOL_DEFAULT_ON, off switch H3_SOL_ATTN=0) only once a sparse arm
  passes seed 52.
- No arm was handed over by ltx-rt-mac after N-E4; no device job after job 262.
- Hand-off: `state/runs/8231/result.json` (written by `state/runs/8231/final-result.py <sha>`). Nothing is left.
