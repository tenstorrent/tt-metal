# Task 1437 state (Mystic CPU reference at 4 s beside the served device clip)
Written 08:25 PST 12-07 by run 5228 from bounded reads. Times PST.

## Rule
- tt-project/t1437/RULE.txt sha256 f91b1dce96c6241b44d0cc767fa34bdbb5758456bdd7836cef4968a594b8ebc5 (written 06:22 PST, before any clip)
- tt-project/t1437/RULE-ADDENDUM.txt sha256 d329f95478c3fa079804f467d9773e0f7e4d367c0979833ad16efe5a2def1c30 (06:56 PST)

## Staged on blx04
- tt-project/t1437/: ref1437.py (render tool, copy of task 1417's, names changed), box scripts bf*.sh + guard1437.sh,
  arms file bf-arms-d26u02.txt (one arm: mystic-s44, seed 44, mystic8, v1tm025.safetensors),
  device chain chain1437.sh / run1437.sh / drive_t1437.py / blx04-submit.sh, post tools post1437.sh, crops1437.py,
  pair1437.py, pulse1437.py, table1437.py, watch1437.sh, CARD.txt (model card read).
- /home/smarton/fasth3/data/t1437/: tree-f0920c13c067 (ltx-rt source tree copy), jit, out/mys (device clips),
  posttest (dry run of the post step on old clips), tmp.

## Reference render (cell ref-s44)
- Box: yyz2-d26u02 (on machines.allowed at 08:19 PST, answers ssh, /home/smarton/fasth3-ref1437 exists there).
- Whether the render runs: see "Box" below (filled after the read-only check of this run).

## Device twin (cells dev-S-s44, dev-O-s44)
- An earlier run started the chain detached. Arm S ended (S.done 08:13 PST). Arm O is blx04 broker job 582,
  submitted 08:13 PST. This run leaves the chain alone and reads no rows.

## Other tasks' folders
- /home/smarton/fasth3/data/t1418/out/mys/mys-ex4-4-S-s4{2,3,4}.yuv: mtimes 01:49-01:50 PST 12-07, before this
  task existed: run 5213 wrote nothing there (the record's redirects were reads). Nothing is written there.

## Left
1. Reference render to its end on the box (8 forwards, state saved after each), RATE note after forward 1.
2. Device arm O (job 582) to its end.
3. Rows (post1437.sh), crops, diff videos, ROWS mystic-ref note, files under /home/smarton/fasth3/private/mystic-ref/.
4. Clean the box, close its change-ledger entry.

## Box
(to be filled)
