# task 1388 notes (times PST) - checkpoint of run 5062, 05:25 12-06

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
- First note to sulphur SENT 05:20: f35ecb1fdf08a936 (reply to 0621b12c0013ccf3; text scratch/note-h3c-sulphur.sent.txt).
  It says the motion row and job 288's result follow in a second note. `ROWS sulphur-note olderos-h3c-10seeds` posted.
- Obligations o496 o497: progress filed 05:20, receipt on o496 05:21 (the note to sulphur).

## Running
- Chain c1388landed (label q7am, tree copy data/t1388/tree-71afe9c2c8b1): blx04 job 288 submitted 05:16, place 3 at 05:22.
  rc: tt-project/state/runs/5062/c1388landed.rc; results tt-project/t1388/c1388landed.results.
- Watcher hc1388landed (scratch/landedcheck1388.sh, detached): when the chain ends it runs the head check on label
  q7am, writes /home/smarton/fasth3/data/t1388/out/q7am/HEADCHECK.txt and posts `ROWS olderos-h3c-headtest-landed`
  itself (last line of the file: `note rc 0` when the note went out).
- Scoring drivers (dynamic_degree): vbten1388 (rc tt-project/state/runs/5033/vbten1388.rc) and vbh3c1388
  (rc tt-project/state/runs/5053/vbh3c1388.rc). No h3t list is resubmitted; h3co clips only after sv's and h3c's.
  Scores at 05:20, served | h3c: 42 0|0, 43 1|-, 44 1|-, 45 1|1, 46 -|0, 47 1|0, 48 1|-, 49 -|-, 50 1|0, 51 1|-.
  Not decided yet: h3c's best case 0.6 against served's worst 0.7 is exactly on the line; one more h3c 0 or served 1 = miss.
- Wait probe: scratch/wait1388.sh (passes when HEADCHECK.txt needs a look, or says pass and the motion row is
  complete or a certain miss, or the drivers ended).

## Next
1. Read HEADCHECK.txt. Pass with `note rc 0`: nothing more to post. No `note rc 0`: post the note by hand. Not pass:
   svr-s45 differs = c66a4ba22f62 changes the served clip (say so, not ours; check with the order's rule); only h3t
   differs: read why before anything else; ours -> one revert commit through `ttp push`, a note, tell the coordinator.
   A failed job: quote its last 20 log lines and first error line (out/q7am/run.last.log) before naming a cause.
2. Motion (G=/home/smarton/fasth3/private/blur-olderos/twopass):
   `grep -h '^VB ' $G/vb/q7a-ex4fl-10-<sv|h3c>-s<seed>-raw.dd*.log | grep -o '"dynamic_degree": *[0-9.]*'`;
   `ROWS olderos-h3c-motion` (h3c mean not lower than served's by more than 0.10; a certain miss before all 20 are
   in is a verdict: say which scores are in and the bound). Second short note to sulphur, reply to 0621b12c0013ccf3,
   ends `[Authored by AI]`: motion holds or the offer is withdrawn, plus job 288's result on the landed head (the
   first note promised it). Drivers still running at a decided verdict: end my own with `ttp detach --stop <job>`
   and say so in a note (never a signal to a scoring process).
3. Hand-off: scratch/MESSAGE-final.md (fill <OFFER> <MOTION> <GRID> <CELL>) into result.json `message`; cells per
   scratch/handoff1388.py plus h3c-rule, h3c-10seeds, h3c-motion, h3c-note-sulphur, landed, landed-note-sulphur;
   obligations o496 o497 progress and receipts; worktree on the task branch; `tp-commit --check` none of t1388.
   No gap-table row: no row of fasth3-rows-owners.json is this task's, and nothing served changes until sulphur
   sends num_inference_steps 4. Follow-up: the default-on change is sulphur's (send 4 on old Eros stream clips).
   Say in the hand-off: ttp push rebased onto c66a4ba22f62; job 275 tested 1f9728c08566, job 288 the landed head.
