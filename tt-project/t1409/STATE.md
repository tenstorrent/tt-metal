# Task 1409 state (times PST, 2026-12-06)
- 07:03 serving read at github/main ba2d18afce02 (note served-shape); 07:08 rule sha256 634ae0b2... noted before any clip; 07:15 job 306 submitted.
- 07:22 blx04 job 306 (label mys, ltx-rt 71afe9c2c8b1): completed exit 0, 17 clips under /home/smarton/fasth3/data/t1409/out/mys. Noise equal per seed.
- 07:23 post step (post1409.sh export near orbit pairs facerows judge) -> /home/smarton/fasth3/private/mystic-h4x/{clips,meas,rows,pairs}.
- 07:24 dynamic_degree list of H4x's 3 orbit clips started (detached vb1409; exabox Slurm job 259813 on bh-glx-110-a08u14, 30 min; logs in private/mystic-h4x/vb/).
- 07:34 looks done (rows/look.json, rows/faces-look.txt), judge re-run: VERDICT MISS: O1, O3, O4; cannot be decided: O2 at frame 120, O1's tracked-DET cell; O8 waits for the scoring.
- 07:35 note ROWS mystic-h4x orbit posted; 07:37 note ROWS mystic-h4x faces posted (texts in rows/note-orbit.txt, rows/note-faces.txt).
- MISS branch of the spec: no sulphur note, no commit, no push. The worktree draft is reverted; it is kept as t1409/draft-prompt-default.patch
  (policy.py row + test row; the test row fails on the base policy: 1 failed, 57 passed; 58 pass with it). Its comment text says the lines hold on the orbit: rewrite it before any landing.
- 07:46 the end is mechanical: `bash t1409/finish1409.sh` (motion1409.sh: the three VB lines -> "O8" in rows/look.json, rows/motion.txt, judge;
  finish1409.py: note `ROWS mystic-h4x motion` once (rows/motion.posted), receipt of o497 once (rows/receipt.filed), the hand-off to $TTP_RESULT).
  It runs once the scoring ended (`ttp detach --check state/runs/5077/vb1409.rc`); exit 3 = a VB line is missing, read private/mystic-h4x/vb/*.dd.log
  and state/runs/5077/vb1409.log; exit 4 = the receipt was refused, file it by hand and run it again. Dry run: T1409_DRY=1,1,1 TTP_RESULT=/tmp/x.json.
