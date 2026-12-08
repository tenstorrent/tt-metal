# Task 1444: HyperFlow Flash on ltx-rt (notes; times PST, 2026-12-07)

Work one step per run, reads small (coordinator, 12:28): no read over 150 lines, logs by `tail -c 1500`.

## State
- Branch `ttp/t1444-hyperflow-flash-on-ltx-rt-as-a-model-opt`, code head `8dd303a1d6d0` on ltx-rt `9ef37adb150f`:
  `7c937b9b08b4` port, `397237914f25` end-to-end device test, `8dd303a1d6d0` `adopt` (class swap on a built
  pipeline), `_lowres_weights` = Flash digest, `_build_transformer` reads the config again.
- CPU: `test_flash_minimax_h3.py` 16 passed (13:0x) on the head. Not yet run: touched minimax_h3 unit tests,
  `ttp slop --diff`, `ttp checks --target origin/ltx-rt`, self-check of the 3 new tests on the base commit.
- Commit hook `check-models-do-not-import-tests` fails on ltx-rt's own `models/tt_dit/tools/diffvae_bench.py:756`
  (LTX file, not ours): commit with `SKIP=check-models-do-not-import-tests`.
- Weights: `/home/smarton/fasth3/data/flash` (52G, ledger 7870). Job data `/home/smarton/fasth3/data/t1444`
  (ledger 7871): `tree-<sha12>`, `dit_cache` (Flash leaf = reflink of task 1445's arm-A leaf, 504 tensors), `jit`
  (reflink of t1429's), `frames`, `cases.json`, `out/<label>/`.
- Rig (project root, tp-committed 84c35d39a16e): `tt-project/t1444/{prep1444.sh,run1444.sh,drive_flash1444.py,
  chain1444.sh,blx04-submit.sh}`.
  - `prep1444.sh <sha>`: stages the tree copy of a head (git archive: minutes under host load; run detached).
  - `run1444.sh <sha> <label> <570|check> <plan> [opt|-]`; labels `flashs*` arm S, `flasho*` arm O, `flashw1*`
    swap Flash first, `flashw2*` swap HyperFlow first.
  - `T1444_SHA=<sha> ttp detach <name> --idle-ok "waits on the blx04 broker" -- bash tt-project/t1444/chain1444.sh
    <name> <label> <plan> [opt|-] [max jobs]` from the project root.
  - Tokens: `[w][h](ex4|mo)s-n(107|124|243|362)-f(4|6|8)-(e|a|t)-s(42|43|44)`, `swaph`, `swapf`
    (w = warm-up clip, not counted; h = rendered by HyperFlow; e first+last, a first picture, t text).
- Arms: S = `MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0` (as 8-step HyperFlow is served); O = S plus AGMM accurate,
  hifi4 on QKV/FF-up/SDPA/VAE matmuls, step cache off, AdaLN precompute off, prompt reuse off.
- Rules written first: `/home/smarton/fasth3/private/flash/RULE-port.txt` (5.1-5.6, 6.1-6.6).
- Reuse list: `/home/smarton/fasth3/private/fast-hyperflow/FLASH-REUSE.txt` (requests, noise hashes, served clips,
  measures, post step). Served S warm: 22.5-22.7 s stream, 20.8 s text, 20.4-22.4 s first picture; forward 2.54 s.

## Learned
- Flash `_timestep_rows` returns `(rows of padded width, None)`: both times go into one host row. Whether the
  device's `StateTensor` time inputs take the width change after a class swap is open until the swap job.
- Task 1445's driver skips every warm-up clip (3-tuple compared with a 4-tuple); fixed in `drive_flash1444.py`.
- Estimate for 6 dense forwards at 10 s: 2.3 s fixed + 6 x 2.54 s = about 17.5 s (author's table 12.87 s).

## Next steps (in the coordinator's order)
1. First job, arm S on the head (see "Running" below); read `out/flashs1/results.jsonl` (call_s, step_t, marks).
2. Rows at 10 s (S and O; text, first picture, first+last) with the split, against 8.0 s; then 5 s (124 frames;
   121 sits under the authors' floor of 124) and 15 s (362) -> note `ROWS flash seconds`.
3. Arm O against task 1445's clip A (rules 5.1-5.4), S against O (5.5), swaps W1/W2 (5.6):
   W1 `flashw1`: `mos-n107-f6-t-s44,swaph,hex4s-n243-f8-e-s44`; W2 `flashw2`: `hmos-n107-f8-t-s44,swapf,
   ex4s-n243-f6-e-s44` (must equal arm S's clip). First clips 6.1-6.6 -> `ROWS flash first-clips` naming the head.
   Delete lossless frames once rows are written (disk order, message id 3804).
4. CPU checks, `why this size:` line (head adds over 400 lines), ponytail review lane, land branch + `ttp push`,
   `landed:` note, note to sulphur.

## Running
- 12:51 PST: detached `flashseq1` (`tt-project/t1444/seq1444.sh 8dd303a1d6d0...`, root commit 9b9d0ce4c8ca): chains
  `flashs1` (arm S) -> if clean `flasho1` (arm O), `flashw1` (Flash, swap to HyperFlow, render), `flashw2`
  (HyperFlow, swap to Flash, render). S/O plan `wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44`, optional
  `wmos-n243-f6-t-s44,mos-n243-f6-t-s44,wex4s-n243-f6-a-s44,ex4s-n243-f6-a-s44`; at most 2 jobs a chain.
- First job: blx04 job 642, accepted 12:51:48 PST, behind jobs 637-641 of other tasks (about 30-40 min).
- Read per chain (project root): `tail -c 600 tt-project/t1444/<chain>.results`; a job's records:
  `/home/smarton/fasth3/data/t1444/out/<label>/{results.jsonl,setup.jsonl,times.json,stopped,done}`; job log by
  `tt-device-mcp logs -j <id> | tail -c 1500` or grep -m 20.
- Probe for the wake: `grep -q 'chain done' tt-project/t1444/flashs1.results` (arm S's chain ended; O and the
  swaps go on behind it); all four: `ttp detach --check tt-project/state/runs/5289/flashseq1.rc`.
- Input checks passed 12:49 PST for all four labels on 8dd303a1d6d0 (build e73131f2687c, Flash leaf 914cbb9c38f9);
  the driver collects on CPU (1 test).
- 12:52 PST update (coordinator): the push gate collects no HyperFlow or Flash unit test file; before the landing
  run by exact id on the head to be pushed and give pass counts: `test_flash_minimax_h3.py` and
  `models/tt_dit/tests/unit/test_minimax_h3_hyperflow.py`; never edit the gate script. Author's branch as is at
  10 s on blx04: 15.9 / 16.1 s a clip (6 x 2.19 s + 0.2 s set-up, decode 1.6 s, sound 0.4 s, encodes 0.5 s).
- 13:00 PST: code head is now `07854f93db9b` = `8dd303a1d6d0` + one test line
  (`test_sol_schedule_minimax_h3.py`: its stub hands the config through `_read_config`, which `_build_transformer`
  now calls). Runtime files equal the head the device jobs run (`git diff --stat 8dd303a1d6d0 07854f93db9b -- models`
  = that test file only). CPU on 07854f93db9b: 51 passed (16 Flash + `unit/test_minimax_h3_hyperflow.py` + the
  7 cases of the changed test), wrapper `/home/smarton/fasth3/data/t1444/tmp/cpu-flash.sh <ids>` through
  `tt-project/harness/bin/fasth3-cpu`.
- 13:00 PST: `ttp checks --target origin/ltx-rt --detach` on 07854f93db9b: output
  `tt-project/state/runs/5289/checks.out`, exit code `checks.rc`; probe `ttp checks --result
  /home/smarton/fasth3/tt-metal/tt-project/state/runs/5289` (`--passed` for pass only).
- The landing head will need its own device run if runtime files change again (review fixes): one arm S job and
  one swap job on that exact head.

## Task 1456 (fix of review 1455), run 5314, 2026-12-07 13:35 PST: stopped on budget, nothing tested

Code commit 0eeeb097b095 holds the edits for findings 1-3. No test has run on it and no device job was started.
- Done in code: transformer file back to ltx-rt (no temb_from_host); base pipeline back to ltx-rt plus the
  _build_transformer config re-read, a new _partition_dir hook and _read_checkpoint_tensors (moved from Turbo);
  Flash: host time embedding, _timestep_rows, read_flash_tensors, create_pipeline override and densified_linears
  gone, _prepare_transformer sets transformer.two_time (endpoint tensors read from the Flash folder, padded),
  _step_endpoints calls MiniMaxH3HyperFlow.endpoints, _read_safetensors goes through the base reader,
  resolve_flash_dir catches LocalEntryNotFoundError; unit tests rewritten on _built_base_pipeline + adopt;
  device test parametrized (task, forwards, duration), no env vars.
- CPU run failed before collecting: wrapper = /home/smarton/fasth3/data/t1444/tmp/cpu-flash.sh with W set to
  worktrees/t1456, through fasth3-cpu. First error line:
  "E   ModuleNotFoundError: No module named 'ttnn.comparison'" (conftest.py:22 ->
  tt_py_test_utils_common/utility_functions.py:18). The t1140-land build's ttnn lacks that module for this
  worktree's conftest; cause not looked into.
- Left: get the two unit files running by exact id and fix what fails; a CPU test that _prepare_transformer
  sets two_time with the gate and padded endpoint weights; each test's failing result without the change;
  ttp slop --diff; land branch from origin/ltx-rt (code commits only) with a true "why this size:" line; the
  arm O PSNR floor written before the compare; blx04 jobs on the land head (arm S, arm O, W1, W2, one case of
  the device test or cut the file); ttp checks --target origin/ltx-rt; the ponytail lane.
- To check on the device: after W1 (Flash then HyperFlow) the rebuilt transformer must not keep Flash's two_time.

## Task 1456, state at 14:20 PST 12-07 (run 5317) — read this first

Heads: task branch `24f696f74b4d`; LAND head `10155687b2b4344e0a38b5d90be9de33b0a08162` (branch `ttp/t1456-flash-land`,
worktree `tt-project/worktrees/t1456-land`, two code commits on origin/ltx-rt `9ef37adb150f`: `4bec3146c5a4` + `10155687b2b4`).
Size: 719 added, 17 deleted, 6 files. No push by this task: the push stays with re-review 1457.
why this size: a whole new model option (314-line pipeline file, 25 net lines of hooks in the base pipeline) with its CPU
tests (270 lines, 17 tests) and device test (110); one model (HyperFlow H3 Flash, user msg 3774), no presets, no default-on
switches, one env var MINIMAX_H3_FLASH_PATH.

Done on the land head:
- CPU tests by exact file: `test_flash_minimax_h3.py` 17 passed, `tests/unit/test_minimax_h3_hyperflow.py` 28 passed
  (`W=<land worktree> fasth3-cpu bash /home/smarton/fasth3/data/t1456/tmp/cpu-flash-1456.sh <files>`, build worktrees/t926).
  The 3 new tests of `10155687b2b4` fail without its pipeline change (3 failed, 14 deselected).
- Review lane (ponytail): first head `4bec3146c5a4` failed on 2 blocks (file fields kept on a swap to Flash; a partial HF
  cache taken as whole); both fixed in `10155687b2b4`; re-review passes it: `runs/5317/ponytail.json` (verdict pass, that head).
  One note left for 1457: the two-time builder is written twice (Flash `:38,265-273`, Turbo `:52,258-267`); a shared base
  helper `_attach_two_time` would edit Turbo's device path, which has no device run here.
- `ttp checks --target origin/ltx-rt` passed on the OLD head only (182+126+750 passed). Rerun on `10155687b2b4` started
  14:10 PST detached: `runs/5317/checks.out`, `checks.rc`; `ttp checks --result <runs/5317>` tells when it ended.
- Expectation written before any device job: `/home/smarton/fasth3/private/flash/RULE-port-add-1456.txt` (true time 13:53 PST,
  its header wrongly says 14:12) and `RULE-port-add-1456b.txt` (14:11 PST: head is now `10155687b2b4`, rules unchanged).

Running: the ONE blx04 broker job (coordinator's update of 13:40 PST), started 14:17 PST as detached `chain1456`
(`tt-project/t1456/launch1456.sh <sha> c1 flashx2 <S plan>+<O plan> 3`): input check, CPU collect, then chain c1
(device-lint, 600 s, preemptable, at most 3 jobs if one ends 7). rc `runs/5317/chain1456.rc`, log `chain1456.log`,
chain files `tt-project/t1456/c1.{state,log,results,collect.log}` (project root; commit them with tp-commit when it ended).
Outputs: `/home/smarton/fasth3/data/t1444/out/flashs2` (arm S: ex4 s44, mos s44/42/43) and `flasho2` (arm O: ex4 s44).
The kernel cache names the swept build path, so job 1 may compile cold and end 7; the chain resubmits (say so if it did).

NEXT (one wake, standard tier), in this order:
1. `cat runs/5317/chain1456.rc`; `tail -c 1500 tt-project/t1456/c1.results`. A failed job: quote its last 20 log lines and
   first error line before naming a cause.
2. Post rows on CPU (usage: head of `tt-project/t1445/post1445.sh`, `rows1445.py`; `tt-project/t1429/steps1429.py rows`;
   `T1419=1 python /home/smarton/chat-run/dark.py /home/smarton/chat-run/chili/ex4-first.jpg <clip>`): rules 5.1-5.4 (arm O
   against the author's `/home/smarton/fasth3/data/t1445/out/flasha1/`), 5.5 (S against O), row H (hitch on mos seeds
   44/42/43 beside the author's 1.94/1.84/1.59, served 1.29), row Y (luma at frames 8, 24, 120 beside the author's clip and
   served `data/t1429/post/clips/hffe5-ex4s-n243-S-e-s44-raw.mp4`), device seconds per 10 s clip from `times.json` beside
   15.9-16.1 s (author's branch) and the 8.0 s target. A port that differs on H or Y has a port fault to fix before landing.
3. `ROWS flash-port` note (at most 3 parts under 1,100 characters); `ttp obligation progress o569` (last 14:16 PST, due
   every 2 h), receipt once the rows are checked.
4. Read `checks.rc` (0 needed). tp-commit the c1.* files; `tp-commit --check`.
5. Hand off done for re-review 1457 with: the size line, the open items (swaps W1/W2 with a render each way and one case of
   the device test file were NOT run: the update allowed one job; the `_attach_two_time` note; landing, the `landed:` note
   and the note to sulphur are 1457's), and the upstream fault (the daemon swept shared build worktree t1140-land at 13:23 PST).

## Task 1456, state at 16:15 PST 12-07 (run 5344): rows read, misses told, handed to re-review 1457

Land head unchanged: `10155687b2b4` on branch `ttp/t1456-flash-land` (not pushed; the push is re-review 1457's).
The one broker job ran as blx04 jobs 675 (exit 7, out of time after the cold compile, resumable) and 684 (exit 0).
Rows: `/home/smarton/fasth3/data/t1456/post/` (script `tt-project/t1456/post1456.sh` in the project root, root commit
f457b839d586). The three `ROWS flash-port` notes are in `scratch/rows{1,2,3}.txt`.

| row (hedgehog ex4 first+last, seed 44 unless said) | A author | S1 old head | S land head | O land head | verdict |
|---|---|---|---|---|---|
| 5.2 latent PCC vs A | - | 0.9887 | 0.9866 | 0.9852 | MISS (line 0.99) |
| 5.3 luma PSNR vs A, mean / min dB | - | 29.24 / 22.96 | 28.85 / 23.28 | 28.03 / 23.42 | holds |
| 5.4 frame 0 vs start picture, dB | 36.37 | 36.50 | 36.81 | 36.78 | holds |
| 5.4 frame 242 vs last picture, dB | 34.14 | 34.15 | 33.24 | 33.14 | at the edge (-1.0) |
| 5.5 S vs O luma PSNR mean | - | - | 29.59 | - | MISS (line 30) |
| Y mean luma f8 / f24 / f120 | 122.4 / 121.4 / 120.4 | 122.3 / 121.4 / 120.9 | 121.0 / 120.3 / 120.1 | 120.7 / 120.0 / 119.7 | MISS (line 0.5) |
| H tracking shot from text, seeds 44 / 42 / 43 | 1.94 / 1.84 / 1.59 | - | 1.67 / 1.79 / 1.60 | - | not worse than A; 2 of 3 over line 8 (1.61) |
| device s per 10 s clip | 15.9-16.1 | 16.72 | 16.73 (text 14.24-14.47) | 25.33 | target 8.0 |

Finding: the old head (both times embedded on the host, float64) matched A on luma and on the last frame; the land
head (on-device mix through `MiniMaxH3TwoTime`, what review 1455 asked for) is 1.1-1.7 grey levels darker at frames 8
and 24 in both arms. Old and land head share the base commit (9ef37adb150f), `step_levels`, `_step_endpoints` and the
formula; the diff between them is only where `emb_t` and `emb_r` are computed. Cause not found. Suspect, untested: the
device's float32 `Timesteps` cos / sin and `ttnn.silu` in the two embedders against the host's float64 (every block
reads this one `temb`, so a small bias repeats in all of them).

Next step (a follow-up, not this task: the coordinator allowed one broker job): one blx04 job on the land head that
reads `transformer.time_embedding(t, r)` back for the 6 steps' levels and compares it with the old host rows
(`git show 8dd303a1d6d0:models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py`, `MiniMaxH3FlashTimeEmbedding`),
then renders ex4s seed 44 with the fix and reads row Y, 5.2, 5.4 and 5.5 again. Open besides: swaps W1 / W2 (rule 5.6),
one case of the device test file, the 2.44 s forward against the author's 2.18 s on the first+last request.

## Task 1456, state at 16:45 PST 12-07 (run 5359): review round 1 failed; waiting for task 1463 — read this first

Review round 1 (run 5353) failed on two findings, both held by running task 1463 (worktree `tt-project/worktrees/t1463`,
it starts at land head `10155687b2b4`): (1) the on-device two-time mix reads 1.1-1.7 grey levels darker than the author's
clip (row Y); (2) the swaps each way (rule 5.6) and one case of the device test file never ran on the landing head.
The review's follow-ups say "fold this into it, start no second task", so this run changed no code and started no job.
My chain c1 ended at 15:37 PST (rc 0); no job of mine is in blx04's line.

True size of land head `10155687b2b4` (`git diff --numstat origin/ltx-rt...ttp/t1456-flash-land`): 719 added, 17 deleted:
base pipeline +24/-1, Flash pipeline file +314, Turbo -15, CPU tests +270, device test +110, test_sol_schedule +1/-1.
No policy file, no preset, no default-on switch; grids of 4, 6 and 8 forwards; one env var MINIMAX_H3_FLASH_PATH.

NEXT (one wake, when task 1463 has ended): `ttp task FastH3 show 1463 | head -c 3000` and its run's result.json.
- It names a final land head built on `10155687b2b4`: fast-forward `ttp/t1456-flash-land` to it
  (`git -C tt-project/worktrees/t1456-land merge --ff-only <sha>`), check its hand-off covers both findings (row Y within
  0.5 grey levels of the author or shown as spread; swaps passed; device test case run or the file cut; checks, the two
  CPU unit files and the review lane on that head), and hand off done naming that head, no_push (the push is task 1457's).
- It failed or ended with (c) "neither matches": hand off done with its rows; the coordinator decides. No device job here.
After landing (task 1457): the lean lane's 6 notes of `runs/5353/ponytail.json` are a follow-up, not this task.

## Task 1456, state at 19:30 PST 12-07 (run 5411): task 1463 not ended; the rest of this task is two model-free wait steps — read this first

- Woken at 19:20 PST because task 1463's status turned to `blocked` (a workspace check of the daemon:
  its worktree is on branch `t1463-land`), which the old probe read as ended. It has not ended: its
  device rows (blx04 job 748, exit 0 at 19:08 PST, `/home/smarton/fasth3/data/t1463/post2/measure.out`)
  are not judged and its head (`t1463-land`, 5335e68f5e7e = 10155687b2b4 + host float64 mix + adopt's
  way back) is not final. Coordinator update 19:25 PST: do nothing on the branch, probe passes only on
  `status: done` of task 1463.
- Nothing changed in this run: `ttp/t1456-flash-land` is still at 10155687b2b4, no device job, no push,
  no review round.
- The two steps left are scripts in the project root (commit d82c6ecf3b17 on fasth3-opt), run by the
  daemon without a model run:
  1. wait: line 2 of `ttp task FastH3 show 1463` reads `status: done` (or the Flash file is already on
     ltx-rt) -> `tt-project/t1456/ff1456.sh`: fast-forwards local `ttp/t1456-flash-land` to the tip of
     `t1463-land`, only if task 1463's record names that tip and it descends from the branch. Exit 3
     (a model run decides) otherwise.
  2. wait: `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py` is on origin/ltx-rt ->
     `tt-project/t1456/landed1456.sh`: tries `ttp task FastH3 superseded 1456 <sha> --ref origin/ltx-rt`
     and writes the done hand-off (no_push) with the landing commit.
- `ttp task superseded` is refused unless the task is done or in review (`runtime/ttp/landed.py`,
  `record_superseded`), so from a waiting task the record cannot come before the done hand-off. The
  script then puts the one command in a follow-up; the coordinator was told by note.
- Test of both scripts: `scratch/test_wait_scripts.sh <ff script> <landed script>` (scratch repo and a
  stand-in ttp; 26 cases pass).
- If a model run is woken (a script exited 3): read its line in the run's log, do by hand only what the
  script would have done, never push, never start a review round.

## Task 1456, state at 22:35 PST 12-07 (run 5487): land branch fast-forwarded to task 1463's final head; one wait left — read this first

- Task 1463 is `done` (probe passed 22:22 PST). Its final head: branch `t1463-land`, commit
  ddc859a8060ce242068819d82414155ab47a401f = 10155687b2b4 + 2c39be07ba8e (host float64 two-time mix)
  + 5335e68f5e7e (adopt's way back, tests) + ddc859a8060c (release() clears the saved time-embedder states).
- Done in this run: `tt-project/t1456/ff1456.sh` run by hand (the daemon did not run it because the spec had
  changed): local `ttp/t1456-flash-land` (worktree `tt-project/worktrees/t1456-land`) moved from 10155687b2b4
  to ddc859a8060c by fast-forward. Size on origin/ltx-rt 9ef37adb150f: 879 added, 29 deleted, 7 files.
  No code edit, no device job, no push, no review round.
- 19:45 PST update: both wait scripts are committed in the project root (d82c6ecf3b17), no `.tmp` file is
  left beside them, `tp-commit --check` lists none of this task's paths.
- What task 1463's hand-off says of the two findings of review round 1 (its record, run 5482): row Y holds
  on the host mix (0.00 / +0.02 / +0.45 grey levels against the author's clip, last frame 34.15 dB); swap W1
  and Flash after the way back bit-identical on the final head (blx04 job 984); W2 by state only on
  5335e68f5e7e (job 767); the device test case was cut at the 600 s limit while compiling (job 777);
  latent PCC 0.98867 against 0.99. The last three are the gaps settled area sa3 accepts and tells with
  the push. `ttp checks` on ddc859a8060c had not passed at its hand-off (parked by the host-load guard):
  re-review task 1457 runs the push checks with its push.
- NEXT (model-free): once `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py` is on
  origin/ltx-rt, the daemon runs `tt-project/t1456/landed1456.sh` (done hand-off, no_push, the landing
  commit; `ttp task FastH3 superseded 1456 <sha> --ref origin/ltx-rt` or its follow-up).
  If a model run is woken instead: do by hand only what that script does; never push, never review.

## Run 5506 (12-07 23:20 PST update, order o569): land-head fix and the swap job on it

- Land head now 297e7379abb5fa9e4d31004895664834fcf8151a on local branch ttp/t1456-flash-land (worktree t1456-land), parent
  ddc859a8060c: 1 file, +1 line in models/tt_dit/tests/unit/test_minimax_h3_adaln_precompute.py (stand-in gets the base
  _timestep_rows). Not pushed; re-review task 1457 reviews this one commit and pushes.
- CPU: 29 passed, 0 failed (10 AdaLN + 19 Flash). ttp checks rc 0 on the head (runs/5506/checks.log): 4 checks passed,
  h3-host-tests 750 passed, 3 skipped; rerun of the added tests skipped (checks collect none).
- Swap job: rig tt-project/t1456/{launch,chain,job,run,swap}1456w.sh, rows1456w.py, note1-w.txt (tp-commit d467f0943bfd);
  tree copy /home/smarton/fasth3/data/t1456/tree-297e7379abb5. Detached wrapper swap1456w (pid 311885, log and rc
  runs/5506/swap1456w.log, .rc). Input check, CPU collect and mesh proof ok (t1456/w1.collect.log, 'T1205 mesh ok');
  chain w1 submitted blx04 job 004 at 23:31 PST (one 600 s preemptable job, MAXJOBS=1).
- The wrapper, after the job: pairs + rows1456w.py into /home/smarton/fasth3/data/t1456/postw (summary.txt, note2.txt,
  rows.err), then sends the 2-part note 'ROWS flash land-head fix' and writes postw/sent.ok. Exit 0 = rows as expected
  and sent; 20 launch or chain failed, 21 records or pairs missing, 22 a row not as expected, 23 a note part not sent.
- Wait: probe = swap1456w.rc exists and (not 0, or the Flash file is on origin/ltx-rt); on pass
  tt-project/t1456/landed1456.sh (tp-commit 3e2042abb9a0) writes the done hand-off only with postw/sent.ok and the
  test fix on origin/ltx-rt, else exits 3 and a model run wakes.
- Next step if woken: read runs/5506/swap1456w.rc and postw/summary.txt (or rows.err, t1456/w1.log, the job's last 20
  log lines in /home/smarton/fasth3/data/t1456/out/flashw1/run.last.log). rc 0 and file not landed: wait again on the
  same probe. No second device job without a new order (one job only; never 1200).

## Run 5664 (12-08 10:12 EST): the port is on ltx-rt; task ends done, no_push — read this first

- Probe passed: runs/5506/swap1456w.rc is 0 and the Flash pipeline file is on origin/ltx-rt.
- Landed by re-review task 1457 at 10:09 EST 12-08: 6 commits 4edcce3a91f9..74111facfc6fabe745c9a08fafa7d949bfcb45e7 on
  e1004b93bcb6. Same patch as land head 297e7379abb5 on 9ef37adb150f (`git patch-id --stable` c09effd8c0d5 for both;
  8 files, +880 -29). `git ls-remote origin refs/heads/ltx-rt` read 74111facfc6f at 10:15 EST. `ttp landed --task 1456`:
  on origin/ltx-rt.
- Swap job 004 (blx04 broker, 02:31-02:41 EST 12-08, exit 0, 1 passed in 244.83 s): H1 = H0 and F2 = F1 bit-identical
  (0 of 243 frames differ, latents identical), all four equal to job 984 of task 1463. Rows:
  /home/smarton/fasth3/data/t1456/postw/summary.txt. Note 'ROWS flash land-head fix' sent in 2 parts (postw/sent.ok).
- Not done here on purpose: no push, no review round, no `ttp task superseded` (the landing is already recorded), no
  landed note or note to sulphur (task 1457's tt-project/t1457/after-push.sh sends each once).
- Nothing is left for this task. Data kept: /home/smarton/fasth3/data/t1456 (450 MB: clips, rows, tree copy).
