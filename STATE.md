# task 1388 state (times PST) - run 5053, 03:35 12-06

Order in force: coordinator update of 03:16 12-06 (h3c on 10 seeds; decision written in advance; $30 stop from 03:20).

## Done
- Code landed 12-05: 8f7435b42188 on origin/ltx-rt. Two-pass arms A B D F G and text-only C closed.
- h3t (nodes 0 10 21 32): 10-seed rows posted (job 245), misses i ii iii iv, withdrawn at sulphur (47f93e3d271df76e).
- RULE-H3C10.txt written 03:18 before any clip (sha256 755488ea...); dated addition 03:23 (sha256 db56b4b0...),
  both posted (`ROWS h3c-rule`, `ROWS h3c-rule addition`).
- Driver arm h3co (h3c + 32 px decode overlap), post1388h3c.sh, vbh3c1388.sh: root commit e842bafc36f4.
- Drift check on scratch/ answered (notes commit 5bdff88545f8).

## Running (detached; rc files in tt-project/state/runs/5053/)
- chain c1388h3c -> blx04 job 263 (submitted 03:24; 600 s preemptable; one job): h3c s45-51, optional h3co s45-51.
  End marker tt-project/t1388/c1388h3c.done.
- post1388h3c (post1388h3c.rc): after the marker writes TABLE-h3c.txt (10 seeds), verdict-h3c.json, TABLE-h3co.txt,
  SEAM-h3co.txt, bgstab rows, twopass/log/post-h3c.done. THE WAKE WAITS ON THIS RC.
- vbh3c1388 (vbh3c1388.rc): after post-h3c.done, dynamic_degree of h3c s45-51 in lists of 3.
- vbten1388 (runs/5033/vbten1388.rc): dynamic_degree of sv/h3t s45-51 and h3c s42-44 (started 02:54-03:15).

- cpu1388land (cpu1388land.rc): CPU tests of the prepared, uncommitted offer-case change in worktrees/t1388-land
  (PDD_STEP_NODES in policy.py; detail in NOTES.md). Nothing of it is committed or pushed.

## Next (detail: NOTES.md "Next")
1. Job 263's outcome; hashes of h3c s45-51 against svr; tables capped; look sheets; look-h3c.json; rerun the table.
2. The six RULE-H3C10 lines from verdict-h3c.json per seed; post `ROWS olderos-h3c-10seeds`.
3. Motion: `ROWS olderos-h3t-motion` (10 seeds) and `ROWS olderos-h3c-motion` when the lists end.
4. h3c holds all but (iii): note to sulphur (reply 0621b12c0013ccf3) + grid commit on ltx-rt + landed notes.
   A miss on (i) (ii) (iv) (v) (vi): rows posted, no offer, hand off.
5. Obligation progress o496, o497 by 05:10; final hand-off (scratch/MESSAGE-final.md reworked, receipts).
