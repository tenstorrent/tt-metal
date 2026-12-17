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
