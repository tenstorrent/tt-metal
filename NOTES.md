# task 1388 notes (times PST) - checkpoint of run 5072, 06:25 12-06

Orders in force: coordinator updates of 05:35 and 06:05 12-06. (1) frame-change note: DONE. (2) hand off `waiting`
on the scoring list's end, no model turns polling; when the scores are in (or 07:30 PST with what is in, missing
seeds named): note `ROWS olderos-h3c-motion`. (3) On a miss of the motion line: NO second note to sulphur, nothing
withdrawn, post the rows and hand off; the coordinator decides. If the line holds: short second note to sulphur
(reply to 0621b12c0013ccf3), note `ROWS sulphur-note olderos-h3c-motion`, hand off. Capped output only.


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

- Head test of the landed head: HEADCHECK pass (blx04 job 288), note `ROWS olderos-h3c-headtest-landed` posted 05:40
  by the watcher (data/t1388/out/q7am/HEADCHECK.txt ends `note rc 0`).
- 06:15 note `ROWS olderos-h3c-framechange` posted (text: scratch/ROWS-h3c-framechange.txt). Script
  tt-project/t1388/framechange1388.py (root commit 74427bb06d25); table G/FRAMECHANGE-h3c.txt, rows
  G/rows/framechange-h3c.jsonl, strips G/stills/framechange-h3c-s<seed>.png for seeds 43 44 46 47 48 49 50 51
  (G=/home/smarton/fasth3/private/blur-olderos/twopass). 10-seed means served | h3c | ratio: consecutive frames
  whole 1.645 | 1.518 | 0.92, head window 4.501 | 4.091 | 0.91; one second apart 0.96 and 0.97. All 10 seeds lower.
- AI look done at all eight strips (06:15): same poses and positions in both arms at frames 0 60 120 180 242,
  camera still in both; no less movement visible in h3c. So any further 1-to-0 seed already has its look
  (seeds 42 and 45 cannot go 1 to 0: 0|0 and 1|1).
- VBench dynamic_degree read from its code: 0/1 per clip, no resize, threshold 18 px at 768, 20 of 80 pairs.
- Obligations o496 and o497: progress filed 06:20.

## Running
- Watcher motion1388 (scratch/motionwatch1388.sh, detached from run 5072, pid 1607549): every 60 s it counts the
  scores; at 20 of 20, or both scoring drivers ended, or 07:30 PST it builds the note with scratch/motion1388.py,
  posts `ROWS olderos-h3c-motion` itself and writes scratch/ROWS-h3c-motion.txt (last line `note rc 0 | why | time`).
  log and rc: tt-project/state/runs/5072/motion1388.log, motion1388.rc.
- Scoring drivers (dynamic_degree): vbten1388 (rc tt-project/state/runs/5033/vbten1388.rc) and vbh3c1388
  (rc tt-project/state/runs/5053/vbh3c1388.rc). Left alone.
  Scores at 06:17, served | h3c: 42 0|0, 43 1|1, 44 1|-, 45 1|1, 46 -|0, 47 1|0, 48 1|-, 49 -|-, 50 1|0, 51 1|-.
  The line holds only if h3c 44 48 49 51 are all 1 and served 46 49 both 0 (0.6 against 0.7, exactly 0.10).

## Next (the wake after motion1388.rc exists)
1. `tail -c 3000 scratch/ROWS-h3c-motion.txt`. No `note rc 0`: post it by hand
   (`python3 scratch/motion1388.py note`, then ttp note). Check the verdict words against the scores.
2. Miss or not decided at 07:30: no second note to sulphur, nothing withdrawn. Line holds: short second note
   (`ttp note --reply 0621b12c0013ccf3 "<text> [Authored by AI]"`: motion holds, job 288 passed on the landed head),
   then note `ROWS sulphur-note olderos-h3c-motion`.
3. Scores still missing at the wake: leave the drivers running, say in the hand-off which seeds are missing and
   that the row can be re-read with `python3 scratch/motion1388.py note`. Do not wait for them in a model run.
4. Hand-off: scratch/MESSAGE-final.md (fill <OFFER> <MOTION> <GRID> <CELL>) into result.json `message`; cells per
   scratch/handoff1388.py plus h3c-rule, h3c-10seeds, h3c-framechange, h3c-motion, h3c-note-sulphur, landed,
   landed-note-sulphur; obligations o496 o497 progress and receipts; worktree on the task branch;
   `tp-commit --check` none of t1388. No gap-table row: no row of fasth3-rows-owners.json is this task's, and
   nothing served changes until sulphur sends num_inference_steps 4. Follow-up: the default-on change is sulphur's
   (send 4 on old Eros stream clips). Say: ttp push rebased onto c66a4ba22f62; job 275 tested 1f9728c08566, job 288
   the landed head (pass).
