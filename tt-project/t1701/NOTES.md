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

## Done (run 6583, 2026-12-10 09:15 EST)

- List vb-1701 ended rc 0 at 09:01 EST: 9 of 9 parts scored, 0 failed; 1691 s of wall time (scoring 1512 s, at most
  8 at once).
- `finish1701.sh` wrote `rows/VBENCH-TTC.txt` (commit 10f282fa7b5d) and copied it to
  `/home/smarton/fasth3/private/flash-look-1210/rows/VBENCH-TTC.txt` (sha256 bf68c01cf17de43f..., a new file there;
  no other file of the look folder touched). The rows script got one more block: TT Console minus Flash stock.
- yyz2-c31u02: `fasth3-score-bean status` at 09:14 EST reads `runs=0`: the run folder is gone, no clip of ours
  stays there. (Two reads at 09:05-09:08 EST failed with the route down while Quad's task 15658 held the box.)
- blx04: data folder `/home/smarton/fasth3/data/t1701` stays under machine change #9073 (ends 2026-12-17).
- ROWS note sent. Nothing left to do.
