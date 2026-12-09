# Task 1624 notes (Flash at 4 forwards: the author's branch on task 1616's rule rows)

Run 6137, started 2026-12-09 03:38 EST. no_push: measurement and notes only. No device job (the pair exists in records).

## Done
- Records read: the author's-branch 4 / 6 pair exists on task 1616's exact request (hedgehog ex4, first + last picture,
  243 frames, 1344x768, seeds 44, 42, 43). Clips of task 1445, rendered on blx04, tree
  4bf18ea1f1538661292cdb6167b1870b8fb50eb4 (label flashA): `/home/smarton/fasth3/data/t1445/out/flasha1/` (6 forwards,
  job 632), `flasha3/` (4 forwards seed 44, job 644), `flasha4/` (4 forwards seeds 42 and 43, job 654).
- Checked equal between the author's clips and task 1616's: start noise sha256 per seed, both sigma grids, start and
  last pictures, the export line (`measure1345.py export ... --arms raw`, tool unchanged between the two posts).
  So task 1445's `post/clips/flashA-*-raw.mp4` are the same encode as task 1616's raw clips.
- `qual1624.sh`: task 1616's qual1616.sh with paths settable and staged exports / frame-step records accepted.
- `cpu/job1624.sh`, `cpu/cpu19`: the job for yyz2-c31u02 (CPUs 44-55, nice 19).

## Results in hand (task 1445's own blx04-measured rows, FINAL.txt; 3-seed means, author 4 / 6)
text 0.203 / 0.161 (+26 %), leaves 0.207 / 0.161 (+28 %), pulse 0.097 / 0.043 (2.25x), Y8 121.2 / 122.2,
Y24 120.5 / 121.6, Y120 119.7 / 120.3, last frame 33.7 / 34.1 dB, frame 0 35.7 / 36.3 dB.
Ours (task 1616) 4 / 6: text 0.201 / 0.166 (+21 %), leaves 0.197 / 0.164 (+20 %), pulse 0.102 / 0.036 (2.9x),
Y8 121.2 / 122.3, Y24 120.6 / 121.8, Y120 119.9 / 120.8, last frame 33.70 / 34.24 dB, frame 0 35.91 / 36.64 dB.
So the misses are in the author's branch too (text within 5 points, pulse over 2x; leaves 8 points apart on the mean).

## Next step
1. Write `cpu1624.sh` (driver in the style of `tt-project/t1603/cpu1603.sh`): stage tools, the six raw exports, json,
   rows.npy, audio.npy and steps records (pcc_vs_S / psnr_vs_S_mean dropped) to
   `yyz2-c31u02:/mnt/raid/smarton/fasth3-t1624`, ledger entry first, run `cpu/job1624.sh` there, copy back to
   `/home/smarton/fasth3/data/t1624/post/`. Launch: `ttp detach cpu1624 --idle-ok "waits on the CPU host" -- bash tt-project/t1624/cpu1624.sh`.
2. Parity of the host re-measure against task 1445's FINAL.txt rows.
3. `table1624.py` -> `/home/smarton/fasth3/private/flash-cuts/t1616-author/TABLE.txt`; copy the three pages
   (`look/*-page.mp4`: author's 6 left, 4 right, diff under colour) there.
4. Model card quote on the 4-forward grid; `ttp obligation receipt o639`; ROWS note; result.json (cells: author-pair, table).
5. Remove the host folder, close the ledger entry.
