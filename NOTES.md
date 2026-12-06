# task 1388 notes (times PST) - checkpoint of run 5062, 05:00 12-06

Order in force: coordinator update of 04:45 12-06: h3c's 10-seed verdict is read (holds i ii iv v vi, misses iii);
the offer goes ahead: head test, checks, review lane, `ttp push`, a `landed:` note per commit, the note to sulphur
(reply to 0621b12c0013ccf3; first lines: the motion row is not in and follows in a second short note, which withdraws
the offer if it misses the motion line). Then `ROWS olderos-h3c-motion`, the second note, hand off. Budget $150.

## Done
- `ROWS olderos-h3c-10seeds` posted (text: scratch/ROWS-h3c-10seeds.txt). RULE-H3C10.txt sha256 db56b4b0...d519.
- Land worktree tt-project/worktrees/t1388-land (branch ...-land) on origin/ltx-rt f0920c13c067, two commits:
  12381e251f60 grid (policy.PDD_STEP_NODES + pdd_step_nodes, pipeline _build_schedulers, test in
  test_lowres_steps), 1f9728c085661fbdeda58b33bd0533edae5f308c decode cell (10, 1344, 768, 3) + test rows. 49 lines.
- Gates on that exact head: CPU tests 338 passed (runs/5062/cpu1388head.log); `ttp checks --target origin/ltx-rt`
  4 passed (runs/5062/checks.log); review lane pass (runs/5062/ponytail.json); head test blx04 job 275 (chain
  c1388land, label q7al, tree copy data/t1388/tree-1f9728c08566): scratch/headcheck1388.py prints HEADCHECK pass:
  plain 3-forward request s45 and s46 = h3c's latent and h3co's frames of job 263, svr s45 = job 245's.
- Root commit daa5e24ae40a (label q7al in run1388.sh, chain1388.sh, drive_t1388.py). Device job cap 8: all used.
- Notes commit 15b08fae89f0 (rows text, headcheck script, note draft); drift check answered.

## Running
- `ttp push --detach` from the land worktree, started 04:54: marker
  tt-project/state/pushes/t1388-20261206-125416-2333499.json (probe: `ttp push --result <marker>`), log beside it.
- Scoring drivers (dynamic_degree): vbten1388 (rc tt-project/state/runs/5033/vbten1388.rc) and vbh3c1388
  (rc tt-project/state/runs/5053/vbh3c1388.rc). No h3t list is resubmitted; h3co clips only after sv's and h3c's.
  Scores at 04:55, served | h3c: 42 0|0, 43 1|-, 44 1|-, 45 1|1, 46 -|0, 47 1|0, 50 1|-.

## Next
1. Push ended: `ttp push --result <marker>`; `git -C tt-project/worktrees/t1388-land fetch origin ltx-rt` and check
   both commits are in origin/ltx-rt. If ltx-rt moved and the push refused: rebase the land branch, redo CPU tests,
   checks, review lane (new ponytail.json in the new run folder), tree copy + head test are NOT repeatable (cap of
   8 device jobs used): ask the coordinator for one more job, or push if the rebase changed none of the 4 files.
2. Notes: `landed: <sha> https://github.com/tenstorrent/tt-metal/commit/<sha> <what>` for each of the two commits.
3. `ttp note --reply 0621b12c0013ccf3 "$(cat scratch/note-h3c-sulphur.txt)"` (3,822 bytes; update its scores line
   first), then `ROWS sulphur-note olderos-h3c-10seeds`.
4. Motion, when sv and h3c have all 10 scores (G=/home/smarton/fasth3/private/blur-olderos/twopass):
   `grep -h '^VB ' $G/vb/q7a-ex4fl-10-<sv|h3c>-s<seed>-raw.dd*.log | grep -o '"dynamic_degree": *[0-9.]*'`;
   `ROWS olderos-h3c-motion` (h3c mean not lower than served's by more than 0.10); second short note to sulphur
   (holds, or offer withdrawn). A scoring list called off: `ttp detach --stop <own job>` and say so in a note.
5. Hand-off: scratch/MESSAGE-final.md (fill <OFFER> <MOTION> <GRID> <CELL>) into result.json `message`; cells per
   scratch/handoff1388.py plus h3c-rule, h3c-10seeds, h3c-motion, h3c-note-sulphur, landed, landed-note-sulphur;
   obligations o496 o497 progress and receipts; worktree on the task branch; `tp-commit --check` none of t1388.
   No gap-table row: no row of fasth3-rows-owners.json is this task's, and nothing served changes until sulphur
   sends num_inference_steps 4. Follow-up: the default-on change is sulphur's (send 4 on old Eros stream clips).
