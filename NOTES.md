# Task 1823 notes (Flash: a 4-forward job runs every forward dense)

State at 19:35 PST 12-13 (run 7155):
- Code commit ec4e4c36866e on origin/ltx-rt 29a2f8f5d5cc: the Flash pipeline file (+11) and its test (+45).
- CPU test: `scratch/pytest.sh $PWD models/tt_dit/tests/models/minimax_h3/test_flash_minimax_h3.py -k "4_forwards_runs_every" -q`
  passes on the head (whole file 87 passed); with the base's pipeline file it gives 6 failed, 6 passed (the six 4-forward cases).
- `ttp checks --target origin/ltx-rt`: 4 checks passed on ec4e4c36866e (run folder 7155, checks.log).
- Commits were made with `SKIP=check-models-do-not-import-tests` (the hook fails on models/tt_dit/tools/diffvae_bench.py:756,
  untouched and the same on origin/ltx-rt).

Records to compare with (task 1801, /home/smarton/fasth3/data/flash-4step/out/):
- 4-step dense text seed 42 (t1801k2-served, clip ...-f4-t-s42-d3): frames fdf46a3ce7ed3b92fe25b165601f37ad793eea0906eb9840a315bd2dd85bbb89,
  audio a34c716221f1b5a839bdf2ec245e981fc3bc8ddaa487288924476d512ffb38d8, 9.79 s (load 38.2).
- 6-step twin, forwards 2-4 sparse (t1801t-served, clip ...-f6-t-s42-d2): frames 2f6c61037810..., audio 41bef797424c..., 11.536 s (load 24.5).
- Must not be: 4-step sparse 2-4 (...-f4-t-s42-d0) frames dfb594bc9eed..., audio 4a2eae98bccb...

Next step: the device job on yyz2-c21u08 (own kit in tt-project/t1823/, own box folder under /mnt/raid/smarton/, tree copy by
hard links from t1801/tree-e0173af8d3b3 plus the files that differ up to my head; worker env adds H3_SOL_SPARSE_STEPS=2-4;
plan wst1s-n243-f6-t-s42,st1s-n243-f6-t-s42,wst1s-n243-f4-t-s42,st1s-n243-f4-t-s42; one job, 570 s). Then the ponytail
review, the land branch and `ttp push`, the notes (landed, sulphur, SENT), result.json.

## State at 19:50 PST 12-13 (after compaction 4)

Done: code commit ec4e4c36866e on origin/ltx-rt 29a2f8f5d5cc; `ttp checks --target origin/ltx-rt` passed on it (4 checks,
run dir 7155). Owner's order 5585 (19:18 PST): land the guard before serving's proof if possible, tell sulphur the commit.

Device kit: `tt-project/t1823/` (job1823.sh, drive1823.py, cases1801.json, tasks/served-sol5d1-sp24-ec4e4c36866e-a29b7b89691c.env,
chain1823.sh, compare1823.py). Box folder `/mnt/raid/smarton/fasth3-c21u08/t1823` on yyz2-c21u08 (tree-ec4e4c36866e hard-linked
against task 1801's tree-e0173af8d3b3, which is only read). Local results: `/home/smarton/fasth3/data/flash-4dense-guard/`
(chain/, joblogs/, out/t1823-served/, compare.json).

Records to equal: 4-forward clip = `t1801k2-served-st1s-n243-f4-t-s42-d3` (frames fdf46a3c..., audio a34c7162..., 9.79 s);
6-forward clip = `t1801t-served-st1s-n243-f6-t-s42-d2` (frames 2f6c6103..., audio 41bef797..., 11.536 s).

Next steps, in order:
1. ledger entry for the box folder (2 days), then `ttp detach chain1823 --idle-ok "waits on the yyz2-c21u08 lock" -- bash tt-project/t1823/chain1823.sh`.
2. read `/home/smarton/fasth3/data/flash-4dense-guard/chain/DONE-LINE` and `compare.json` (`COMPARE EQUAL` in chain.log).
3. ponytail review (opus subagent) of `git diff 29a2f8f5d5cc..ec4e4c36866e`; `$TTP_RUN_DIR/ponytail.json`.
4. equal: fetch ltx-rt, land branch with only the code commit, `ttp push --detach`; `ttp note 'landed: ...'`; note to sulphur
   (commit; key 4 alone runs dense; its two keys stay harmless; seconds; serve line names the commit; tests commit
   38482fb60f57 on ltx-rt since 19:07 PST; split voice warm-up +31.6 s is an upper bound, ask for its worker-start seconds);
   `ttp note 'SENT flash 4-step dense guard: <id>'`; then line 1 of /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt
   (only if my commit is the tip of origin/ltx-rt) and `ttp note 'SERVE line: <old> -> <new> at <HH:MM> PST'`.
   A hash differs: no push; `ttp note 'DIFF flash 4-step dense guard: <what>'`.
5. result.json (message for the chat, self_check, conclusion line, cells, gap line, no_push naming the landed commit).

## State at 19:50 PST 12-13 (after the device job)

- Device job t1823g1-034423 on yyz2-c21u08: rc 0, 132 s on the device, `COMPARE EQUAL`.
  - key 4 alone under the worker's sparse 2-4, no dense key: frames and audio equal the 4-step dense record
    (fdf46a3ce7ed / a34c716221f1), dense set [T,T,T,T], 9.738 s at load 22.9 (record 9.79 s at load 38.2).
  - 6 forwards, same worker env: frames and audio equal its twin (2f6c61037810 / 41bef797424c),
    dense set [T,F,F,F,T,T], 11.607 s at load 23.4 (record 11.536 s at load 24.5).
  - Results: /home/smarton/fasth3/data/flash-4dense-guard/ (compare.json, chain/chain.log, out/t1823-served/).
  - Box hours row added (132 s). Box folder ledger entry #10164.
- Checks passed on ec4e4c36866e ($TTP_RUN_DIR/checks.log). Ponytail review: pass ($TTP_RUN_DIR/ponytail.json).
- Next, in this order: land branch at ec4e4c36866e -> `ttp push --detach`; `ttp note 'landed: ...'`; note to
  sulphur (commit, key 4 alone is dense, its two keys stay harmless, the seconds, serve line, tests commit
  38482fb60f57, the +31.6 s upper bound and the ask for its own seconds); `ttp note 'SENT ...'`; serve line 1 of
  /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt (only if my commit is the tip); `ttp note 'SERVE line: ...'`;
  `tp-commit --check`; result.json.

## State at 19:56 PST 12-13 (the push is refused by the landing guard)

- Land branch `ttp/t1823-flash-a-4-step-job-runs-every-forward-de-land` at ec4e4c36866e (local, code commit only, on
  origin/ltx-rt 29a2f8f5d5cc). `$TTP_RUN_DIR/ponytail.json` names it with verdict pass; `ttp checks` passed on it.
- `ttp push --detach` from it: refused, "task #1823's spec does not ask it to land on origin/ltx-rt ...".
  `ttp push --land --detach`: refused, "`--land` needs a passed review of this exact commit (ec4e4c3686) ... Commit, run
  `ttp checks` and hand off; the review lands the change".
- Cause (harness `runtime/ttp/settinghold.py`, `lands`): the spec's step 5 wording ("If the hashes are equal: `ttp push`
  to ltx-rt ...") is not one of the patterns the guard reads as a landing step. Not worked around.
- 19:53 PST: `ttp note "missing-entry: task 1823's spec ... | ... | order #5585"` sent. No update had come by 19:56.
- Next: one more `ttp push --detach` from the land branch (after `git fetch origin ltx-rt`). If it goes through: wait for
  its result, then `tt-project/t1823/post-land.sh` (landed note, serve line if my commit is the tip, note to sulphur,
  SENT note; markers in `/home/smarton/fasth3/data/flash-4dense-guard/post/`). If it is still refused: hand off so the
  review lands the code commit, with `post-land.sh` as the step after the landing.

## State at 20:05 PST 12-13 (hand-off: the review lands the code, then `post-land.sh`)

- ltx-rt moved to 232250cdd29c (keyframe VAE rows, no Flash file). Task branch rebased onto it: the code commit is now
  7927a5153b70 (same patch as ec4e4c36866e, on which the device job ran); the land branch points at it. On the rebased
  head: Flash + prompt-reuse tests 100 passed; `ttp checks --target origin/ltx-rt` 4 checks passed on eefd55dcbde7.
- A third `ttp push --detach` at 19:57 PST was refused the same way. No answer to the missing-entry note by 20:05.
- 20:01 PST: note b38a0453f53a5c00 to sulphur: the request for its worker-start seconds with the split voice warm-up key
  (time-bound to its proof), the tests commit 38482fb60f57, and that the guard is device-checked but not on ltx-rt yet.
- Left after the landing: `tt-project/t1823/post-land.sh` (`--probe`: exit 0 once the commit is on ltx-rt). It sends the
  landed note, moves the serve line only if the commit is the tip, sends sulphur the commit, then the SENT note.
  Markers and log: `/home/smarton/fasth3/data/flash-4dense-guard/post/`.

## State at 20:06 PST 12-13: hand-off sent back once by the de-slop scan of the kit
- The scan named the kit under tt-project/t1823/ (not the code change). Changed, comments only (py_compile and bash -n
  pass; the files the device job ran are in commit 8ce3bb85495d): chain1823.sh lines 3 and 14, drive1823.py lines 180,
  231 and 1014, job1823.sh lines 31-32.
- Left and answered in result.json: drive1823.py is task 1801's drive1801.py with 3 lines changed and job1823.sh its
  job1801.sh with 27, kept whole so the two clips come from the same code as the records they are hashed against; the
  helper names the scan lists (fetch, finish, now, on_signal, say, rows) are local to these standalone scripts.
- Next step: none in this run beyond the hand-off; after the landing run
  /home/smarton/fasth3/data/flash-4dense-guard/post/post-land.sh (see above).

## Task 1837 (fix of review 1835's ponytail findings; not for the push branch)
- The cut is task 1828's commit 18faa5638db1, cherry-picked here unchanged: `_is_sol_dense_step` loses
  `and not self._warming` and its comment, the test loses its warm-up lines and its env-parsing set-up.
- Task 1828 lands that commit on ltx-rt; this branch is review only (`no_push`).
