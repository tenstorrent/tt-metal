# task 1388 notes (times PST) - checkpoint of run 5062, 05:22 12-06

Orders in force: coordinator updates of 04:45 and 05:15 12-06. h3c's 10-seed verdict is read (holds i ii iv v vi,
misses iii); the offer goes ahead. 05:15: ltx-rt took c66a4ba22f62 (token refiner rows, not ours) under our push, so
run the head-test plan once on the landed head, note `ROWS olderos-h3c-headtest-landed` (which job tested which
head); the note to sulphur names the landed commits and that job. If hashes differ from clips rendered before
c66a4ba22f62: first find whether that commit alone changes the served clip (svr-s45 is that arm: our commits do not
touch the 4-forward path, job 275 proved it) before reading it as ours. A fail that is ours: one revert commit
through `ttp push`, a note, tell the coordinator in the hand-off.

## Done
- `ROWS olderos-h3c-10seeds` posted (scratch/ROWS-h3c-10seeds.txt). RULE-H3C10.txt sha256 db56b4b0...d519.
- LANDED 05:14: origin/ltx-rt = 71afe9c2c8b117ff101fdb7cd53a928335fcd8b8 (decode cell) on 1b602d8126be (grid) on
  c66a4ba22f62. They are ttp push's rebase of 1f9728c08566 / 12381e251f60. Both `landed:` notes posted.
- Gates before the rebase, on 1f9728c08566: CPU tests 338 passed, `ttp checks` 4 passed, review lane pass
  (runs/5062/ponytail.json), head test blx04 job 275 HEADCHECK pass. The push's own checks passed after the rebase.
- Root commits daa5e24ae40a (label q7al) and 8561fb1bd827 (label q7am, task job cap 9 by the 05:15 order).
- Obligations o496 o497: progress filed 05:20.

## Running
- Chain c1388landed (label q7am, tree copy data/t1388/tree-71afe9c2c8b1): blx04 job 288 submitted 05:16, place 3.
  rc: tt-project/state/runs/5062/c1388landed.rc; results tt-project/t1388/c1388landed.results.
- Scoring drivers (dynamic_degree): vbten1388 (rc tt-project/state/runs/5033/vbten1388.rc) and vbh3c1388
  (rc tt-project/state/runs/5053/vbh3c1388.rc). No h3t list is resubmitted; h3co clips only after sv's and h3c's.
  Scores at 05:06, served | h3c: 42 0|0, 43 1|-, 44 1|-, 45 1|1, 46 -|0, 47 1|0, 50 1|-.

## Next
1. Job 288 ended: `python scratch/headcheck1388.py 71afe9c2c8b117ff101fdb7cd53a928335fcd8b8 q7am` (python_env).
   Pass: `ttp note "ROWS olderos-h3c-headtest-landed ..."` (job 275 tested 1f9728c08566, job 288 the landed head
   71afe9c2c8b1; hashes, render_s). svr-s45 differs: c66a4ba22f62 changes the served clip, say so, not ours.
   Only h3t differs: read why before anything else; ours -> revert through `ttp push`.
2. Note to sulphur: fill <JOB> and <RESULT> in scratch/note-h3c-sulphur.txt, refresh its scores line (or, if all 20
   scores are in, state the motion row there), keep it under 4,000 characters, send
   `ttp note --reply 0621b12c0013ccf3 "$(cat scratch/note-h3c-sulphur.txt)"`, then `ROWS sulphur-note olderos-h3c-10seeds`.
3. Motion, when sv and h3c have all 10 scores (G=/home/smarton/fasth3/private/blur-olderos/twopass):
   `grep -h '^VB ' $G/vb/q7a-ex4fl-10-<sv|h3c>-s<seed>-raw.dd*.log | grep -o '"dynamic_degree": *[0-9.]*'`;
   `ROWS olderos-h3c-motion` (h3c mean not lower than served's by more than 0.10); second short note to sulphur
   (holds, or offer withdrawn). A scoring list called off: `ttp detach --stop <own job>` and say so in a note.
4. Hand-off: scratch/MESSAGE-final.md (fill <OFFER> <MOTION> <GRID> <CELL>) into result.json `message`; cells per
   scratch/handoff1388.py plus h3c-rule, h3c-10seeds, h3c-motion, h3c-note-sulphur, landed, landed-note-sulphur;
   obligations o496 o497 progress and receipts; worktree on the task branch; `tp-commit --check` none of t1388.
   No gap-table row: no row of fasth3-rows-owners.json is this task's, and nothing served changes until sulphur
   sends num_inference_steps 4. Follow-up: the default-on change is sulphur's (send 4 on old Eros stream clips).
