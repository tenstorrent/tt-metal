# t1622 notes (Flash first + last rungs at 1536x672 and 768x1344, seed-44 on-against-off pairs)

## State, run 6121 (2026-12-09, 03:30 EST)

Done:
- Pictures fitted (fit1622.py): /home/smarton/fasth3/data/t1622/frames/ex4-{first,last}-z{1536x672,768x1344}.png, FIT.json beside them.
- Rule file, before any clip: /home/smarton/fasth3/private/flash/RULE-add-1622.txt (sha256 bd7bb992...), copy here (commit 3f5864e6bc05).
  Never rewrite it: a change is a dated addendum file.

Lane choice (03:30 EST): yyz2-c21u08 (host bh-glx-803-c21u08, folder /mnt/raid/smarton/fasth3-c21u08, lock `yyz2-c21u08`).
It is the only lane with a finished and checked tip build: DONE-build-a29b7b89691c, DONE-check-a29b7b89691c, tree-b3c81d4fdda5.
yyz2-d30u08 had a build-a29b7b89691c folder but no DONE marker and no tree-b3c81d4fdda5 at 03:30 EST; its lock was held by Quad task 15399.

Plan of step 2 (render chain), files all under tt-project/t1622/:
- drive_flash1622.py = t1603/drive_flash1603.py with the picture-size asserts made per plan size (lines 130, 415, 431).
- lane/job1622.sh = the box's bin/job1620.sh (lane/job1620.orig.sh) with names, driver path in/drive_flash1622.py and
  T1205_FRAME/T1205_END = in/frames/ex4-{first,last}-z<size>.png taken from the plan's size.
- lane/t1622-on.env: T1593_TREE=tree-b3c81d4fdda5, T1593_BUILD=build-a29b7b89691c, T1603_CONVERT=1; t1622-off.env adds MINIMAX_H3_AGMM_TABLE_FLOOR=0.
- lanehold1622.sh (one hold: ON then OFF, 570 s), lane1622.sh (chain: four cells in turn, each hold under `ttp lock yyz2-c21u08`, then rsync).
- Plans: w + clip token `ex4s-z<size>-n243-f6-e-s44` (10 s) and `...-n362-...` (15 s). Labels flashon-t1622-<cell> / flashoff-t1622-<cell>.
- Results come back to /home/smarton/fasth3/data/t1622/out/<label>/ (json, mp4, rows, frames/*.yuv, audio).
- Launch: `ttp detach lane1622 --idle-ok "waits on the yyz2-c21u08 lock" -- bash tt-project/t1622/lane1622.sh`; hand off waiting.

Step 3 (measures, on blx04 through fasth3-cpu as task 1488 took them): tools in /home/smarton/chat-run/, t1429/steps1429.py, t1438/pulse1432.py,
private/sharp-chili/crisp.py, t990/bgstab.py; t1488/qual1488.sh lines 35-36, 114-169, 315-341 show the calls and the table rows.
Copies under t1622/tools/ for hard-coded 1344x768 windows; each copy first reproduces the original's numbers on a task-1488 clip.
VBench only through harness/bin/fasth3-score --list (detached). Outputs: /home/smarton/fasth3/private/flash/firstlast-rung-shapes/.

Step 4: table (t1584/SHAPES.txt row style), t1611/table1611.py RENDERED map + rebuild SHAPES-72.txt, ROWS note, one note to sulphur,
`ttp obligation receipt o569`.

Not yet done at 03:30 EST: every file of step 2, the staging on the box, its change-ledger entry, the detached chain, obligation progress.
