# task 1388 notes (times PST) - FINAL, run 5079, 07:50 12-06

Order in force: coordinator update of 06:35 12-06: the offer of h3c to sulphur STANDS on a miss of the motion line
(standing rule of message id 3135); RULE-H3C10 is not rewritten; second note to sulphur with the numbers; hand off
done. All done in run 5079; nothing runs; no next step.

## Run 5079 (07:30-07:50)
- 07:30 the watcher posted `ROWS olderos-h3c-motion` (scratch/ROWS-h3c-motion.txt, `note rc 0`): the motion line is
  MISSED, certain with 18 of 20 scores. seed served|h3c: 42 0|0, 43 1|1, 44 1|-, 45 1|1, 46 0|0, 47 1|0, 48 1|1,
  49 1|-, 50 1|0, 51 1|0. Served 8 of 10; h3c 3 of 8; lower by at least 0.30 whatever 44 and 49 score.
- 07:40 second note to sulphur sent: 3b16f796639336e1 (reply to 0621b12c0013ccf3), 1789 characters, text
  scratch/note-h3c-motion-sulphur.sent.txt. Then note `ROWS sulphur-note olderos-h3c-motion`.
- 07:42 scoring drivers vbten1388 (runs/5033) and vbh3c1388 (runs/5053) stopped with `ttp detach --stop --why`;
  h3c seeds 44 and 49 stay unscored. `ttp detach --list`: none of this task running.
- origin/ltx-rt = 71afe9c2c8b117ff101fdb7cd53a928335fcd8b8 at 07:45 (the landed head is still the tip).
- Obligations o496 o497: progress and receipt filed. MESSAGE.md rewritten from scratch/MESSAGE-final.md.
- No device job, no build, no code change in this run.
- 08:10 the hand-off's scan of scratch/ sent the hand-off back once. Removed five finished one-off scripts
  (handoff1388.py, wait1388.sh, landedcheck1388.sh, motionwatch1388.sh, patch1388.py; none was running) and
  split scratch/motion1388.py into small functions with the rule's numbers named; its `note` output is
  byte-identical before and after (18 scores in). scratch/headcheck1388.py unchanged.

## Earlier runs: done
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
Nothing. The watcher motion1388 ended rc 0 at 07:30; the scoring drivers were stopped at 07:42 (run 5079).

## Next
None: the task is handed off done in run 5079. The row can be re-read with `python3 scratch/motion1388.py note`.
No gap-table row: no row of fasth3-rows-owners.json is this task's, and nothing served changes until sulphur sends
num_inference_steps 4 on old Eros stream clips (its own A/B decides; the default-on change is sulphur's).
