# Task 1654: Flash first + last, floor rung keyed by canvas

Run dir of the first run: tt-project/state/runs/6305. Times are EST (host logs are UTC, EST = UTC-5).

## Done

- Code + CPU tests, commit 3677a43b07ae (H1), parent e6b750851e27 (the ltx-rt tip at 10:40 EST 12-09).
  - `FLASH_NO_FLOOR_RUNGS = {(1344, 768): (77824,)}` (pixels, height x width) in pipeline_minimax_h3_flash.py;
    `_request_ladder(..., canvas=None)` drops those rungs unless `MINIMAX_H3_FLASH_FLOOR_EVERY_CANVAS=1`.
  - pipeline_minimax_h3.py passes `canvas=(latent_height, latent_width)` through `_denoise`, `_vsa_geometry`,
    `_select_bucket`, `_request_ladder` (the same lines task 1633 adds).
  - Test rows in test_flash_minimax_h3.py: `test_first_last_at_768x1344_takes_no_floor_rung_at_10_s_and_every_other_cell_keeps_its_rung`
    (7 ids), and the keyframes-reach test passes `canvas=(84, 48)`.
  - Head: 273 passed in 63.17 s over test_flash_minimax_h3.py test_vsa_geometry_minimax_h3.py
    test_vsa_oracle_minimax_h3.py test_trace_release_minimax_h3.py test_lowres_steps_minimax_h3.py.
  - Base e6b750851e27 with the head's test file (flag name inlined), `-k "takes_no_floor_rung or keyframes_reach"`:
    8 failed, 41 deselected (`TypeError: ... _select_bucket() got an unexpected keyword argument 'canvas'`).
- Hedge head H2 = c1c2bd5c8ad3 (branch `t1654-h2`, worktree `<run dir>/h2`): H1 cherry-picked onto task 1633's land
  head a3bcb6465a02. 276 passed in 61.46 s over the same five files. Used only if 1633 lands before this task.
- Commit hook `check-models-do-not-import-tests` fails on models/tt_dit/tools/diffvae_bench.py:756 (not mine):
  commit with `SKIP=check-models-do-not-import-tests`.
- CPU test env: `W=<worktree>; B=/home/smarton/fasth3/data/builds/b2e63e2e2004;
  TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools LD_LIBRARY_PATH=$B/build_Release/lib
  ttp clip -- /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest <files> -q -p no:cacheprovider`.

## Device proof (step 3): design

Lane yyz2-d30u08, folder /mnt/raid/smarton/fasth3-d30u08, build-a29b7b89691c (the build key of base and both heads).
Staged by stage1654.sh: tree-a3bcb6465a02, tree-c1c2bd5c8ad3,
bin/job1654.sh, in/drive_flash1654.py, tasks/t1654-*.env, in/frames/ex4-{first,last}-z768x1344.png (from
/home/smarton/fasth3/data/t1622/frames on blx04) and ex4-{first,last}-z1344x768.png (copies of ex4-{first,last}.png).

Plans (warm-up clip, then the clip): `wex4s-z768x1344-n243-f6-e-s44,ex4s-z768x1344-n243-f6-e-s44` and the same
with z1344x768. Pairs, both arms in one hold:
- (a) base tree with MINIMAX_H3_AGMM_TABLE_FLOOR=0 against head tree default, 768x1344: frames and audio sha equal.
- (b) base tree default against head tree default, 1344x768: frames and audio sha equal.
Base/head = e6b750851e27/3677a43b07ae while the ltx-rt tip is e6b750851e27; a3bcb6465a02/c1c2bd5c8ad3 once 1633
has landed a3bcb6465a02. Another tip: rebase, retest, restage.

Scripts live in tt-project/t1654/ (job1654.sh, hold1654.sh, proof1654.sh, undo1654.sh), started with
`ttp detach proof1654 --idle-ok "waits on the yyz2-d30u08 lock" -- bash tt-project/t1654/proof1654.sh`.
Records come back to /home/smarton/fasth3/data/t1654/; the verdict is in tt-project/t1654/VERDICT.txt.

## Next step

See the "State" section at the end (kept current).

## After the proof (step 4)

Land branch off origin/ltx-rt with the code commit only, added lines under 400, `ttp slop --diff`, ponytail lane
if asked, `ttp checks --target origin/ltx-rt`, `ttp push --detach`. Then: `landed:` note (commit, the cell, the key,
seconds of the two proof clips with host load); note to sulphur (rung 82688 at 10 s 768x1344 first + last, 1.1 to
1.5 s a call slower, warm traces of this shape to be made again, `MINIMAX_H3_FLASH_FLOOR_EVERY_CANVAS=1` turns it
back); /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt line 1 (backup `.bak-1209h`) and `fasth3-serve-stale`;
`ttp obligation receipt o569 "<evidence>"`; remove worktree `<run dir>/h2` and branch `t1654-h2`; run undo1654.sh
and close the change-ledger entry; result.json with `message` (commit link, both hash proofs, seconds, note ids).
context_gaps: TABLE.txt section F ("the rung stays at 10 s 768x1344", nine-seed look) against the coordinator's
decision; the unrelated failing commit hook; the landing race with task 1633.

## State

- Landing head: c1c2bd5c8ad3c0e59deacc8f1fcaf769ed0edace (branch `t1654-h2`, worktree `<run dir 6305>/h2`) = the code
  commit 3677a43b07ae cherry-picked onto a3bcb6465a02 (task 1633's landing, the origin/ltx-rt tip at 10:42 EST 12-09).
  276 CPU tests pass on it. The land branch must point at this very commit (the proof runs on it).
- Proof scripts: tt-project/t1654/ (stage1654.sh, hold1654.sh, proof1654.sh, verdict1654.py, undo1654.sh, lane/).
  Base = a3bcb6465a02, head = c1c2bd5c8ad3, build-a29b7b89691c, lane yyz2-d30u08.
- Staged on the lane (change ledger #8715 and #8716, undo `bash /home/smarton/fasth3/data/t1654/undo1654.sh`):
  tree-a3bcb6465a02, tree-c1c2bd5c8ad3, bin/job1654.sh, in/drive_flash1654.py, tasks/t1654-{base,base-off,head}.env,
  in/frames/ex4-{first,last}-z{768x1344,1344x768}.png.
- 10:44 EST: first chain `proof1654` ended at once with rc 3: the base tree was not on the lane (no device time used).
- 10:53 EST: base tree staged, chain relaunched as `proof1654b` from /home/smarton/fasth3/data/t1654:
  log and rc in tt-project/state/runs/6305/proof1654b.{log,rc}; last log line `PROOF1654 DONE rc=<n>`
  (0 both proofs hold, 5 a proof fails, 9 ltx-rt moved: rebase first, 3 a staged file is missing).
  Records: /home/smarton/fasth3/data/t1654/out/t1654-{a,b}-{base,head}/, verdict /home/smarton/fasth3/data/t1654/out/VERDICT.txt.
- Next: when the rc file is there, read VERDICT.txt; rc 0: copy it to tt-project/t1654/VERDICT.txt, commit, then step 4
  (land branch at c1c2bd5c8ad3, checks, push, notes, serve file, receipt for o569, undo + close #8715 and #8716).
- 10:52 EST: pair (a) holds (read on the lane): base a3bcb6465a02 rung off and head c1c2bd5c8ad3 default both at rung
  82688, frames sha256 56f7448572d6f8e7..., audio fd4b87a59fdb72d5...; call 17.551 s (load 3.73) against 17.611 s
  (load 4.06). Pair (b) rendering. Land worktree: /home/smarton/fasth3/data/t1654/land, branch
  `ttp/t1654-flash-first-last-floor-rung-keyed-by-can-land` at c1c2bd5c8ad3 (the h2 worktree is gone). 76 added lines,
  `ttp slop` clean. `ttp checks --target origin/ltx-rt --detach` started there at 10:50 EST: output and rc in
  tt-project/state/runs/6305/checks.{out,rc}. Draft of the sulphur note: tt-project/t1654/note-sulphur.txt
  (fill @A_HEAD@, @A_LOAD@, @B_HEAD@, @B_LOAD@). Ledger entries to close after the undo: #8715, #8716.
- 10:55 EST: both hash proofs hold (tt-project/t1654/VERDICT.txt, chain `proof1654b` rc 0). 4 checks pass on c1c2bd5c8ad3.
- 10:57 EST: landed c1c2bd5c8ad3c0e59deacc8f1fcaf769ed0edace on origin/ltx-rt (`ttp push` from the land branch,
  fast-forward from a3bcb6465a02). `landed:` note sent. Note to sulphur: d7b0a604db8f1024 (text in
  tt-project/t1654/note-sulphur.txt). Serve file line 1 names the commit (backup `.bak-1209h`; the turn-back key
  `MINIMAX_H3_FLASH_FLOOR_EVERY_CANVAS=1` is appended to its line 2); `fasth3-serve-stale` rc 0.
- 11:00 EST: receipt filed on o569; lane undo run (nothing of this task left on yyz2-d30u08), ledger #8715 and #8716
  closed; land worktree removed. Nothing is left but the hand-off (result.json, `no_push` naming the landed commit).
- 11:10 EST: hand-off check sent the first hand-off back for the de-slop scan of the drivers in tt-project/t1654/.
  Fixed: header comments and the driver's docstring now state the rule (no task history), helper names `_run` and
  `say` renamed (`_run_plan`, `job_say`, `proof_say`); code paths unchanged. Left and answered in result.json: magic
  numbers, 2 long functions and 1 global of the lane driver (a copy of the earlier lane driver, off the push branch).
