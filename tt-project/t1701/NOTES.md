# Task 1701: VBench rows of TT Console's LightX2V clips (text only, seeds 44, 42, 43)

no_push: rows and notes only; nothing for ltx-rt. No device job, no render, no speed measurement.

## State (run 6575, 2026-12-10)

- Clips copied from the chat run's folder `/home/smarton/chat-run/flash-look/` (read only, another party's) to
  `/home/smarton/fasth3/data/t1701/ttc/` (sha256 equal to the source); machine change #9073 on blx04 records the
  data folder (undo `rm -rf /home/smarton/fasth3/data/t1701`, ends 2026-12-17 07:13 EST).
- ffprobe: all three are 1344x768, 243 frames, 24 fps, H.264 High with B-frames, yuv420p, crf 23; video
  3.512 / 3.583 / 3.683 Mb/s for seeds 44 / 42 / 43. The facts of both encodes are in the head of the rows file
  (text in `vbrows1701.py`).
- Scoring list `vb-list.txt` (9 lines: the three parts a clip of task 1693's list vb-1693) started 08:33 EST as
  detached job vb-1701: `FASTH3_SCORE_BEAN_HOST=yyz2-c31u02 fasth3-score --bean --list vb-list.txt`
  (log and rc: `tt-project/state/runs/6575/vb-1701.log`, `.rc`). Run folder on the host:
  `/mnt/raid/smarton/fasth3-score/runs/1796909592-2347915` (the tool deletes it when the list ends).
  The VB lines land in `/home/smarton/fasth3/data/t1701/vb/ttc-lightx2v-s<seed>-{fast,ms,dd}.log`.

## Next step

1. Once `vb-1701.rc` exists: `tt-project/t1701/finish1701.sh` (writes `rows/VBENCH-TTC.txt`, copies it to
   `/home/smarton/fasth3/private/flash-look-1210/rows/VBENCH-TTC.txt`). A list that ended with rows left:
   start the same detached command again (scored lines are skipped), never a second route.
2. `ttp lock yyz2-c31u02 -- tt-project/harness/bin/fasth3-score-bean status yyz2-c31u02`: the run folder above
   must be gone; else record what stays with `ttp machines change add yyz2-c31u02`.
3. `ttp note "ROWS ..."` with the full table and the label line; tp-commit the rows file; final hand-off with the
   table in `message` and cells ttc-s44, ttc-s42, ttc-s43.
