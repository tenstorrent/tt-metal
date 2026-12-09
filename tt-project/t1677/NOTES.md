# Task 1677 notes (Flash first + last 10 s 768x1344: the author's branch on seeds 49, 52, 51)

All times EST (America/Toronto).

## Step 1: records (done 18:50 EST 12-09)

- Author's seed-49 run: task 1655, blx04 broker job 480 (10:40-10:45 EST 12-09), driver `tt-project/t1655/drive_flash1655.py`,
  run script `tt-project/t1655/runfl1655.sh` (every H3_/MINIMAX_H3_/TT_DIT_/LTX_EXPORT_ variable unset, only model and cache paths
  set). Token `ex4s-z768x1344-n243-f6-e-s49`, no warm-up clip. Final latent a00b0c79, noise cf778d647fa349fc, raw export kept
  0.676 / 0.68 / 0.673 / 0.991 (kept_min 0.673).
- Pictures and prompt of task 1668's sweep: `/home/smarton/fasth3/data/t1622/frames/ex4-{first,last}-z768x1344.png`
  (sha256 5d26437ea984 / 431974964a39), cases `/home/smarton/fasth3/data/t1445/cases.json` (sha256 7f0e4d9a9d79). On the lane
  they sit at `/mnt/raid/smarton/fasth3-d30u08/in/frames/` and `in/cases.json` (seen 18:45 EST; sha checked in the prepare step).
- The author's built tree on yyz2-d30u08 (task 1672, ledger 8768): `/mnt/raid/smarton/fasth3-d30u08/t1672/`
  (tree-4bf18ea1f153, main-87a83b29395d, jit/, dit/, CACHE-OK). First + last at 768x1344 never ran there with his tree: its
  kernels compile in my one job (cold). Order 49, 52, 51 drops seed 51 first if the time runs out.
- Dollars spent by the eight tasks of the line (`ttp task FastH3 show <id> --json`, spent_usd, read 18:47 EST 12-09):
  1611 $6.93, 1603 $43.46, 1622 $30.65, 1644 $33.26, 1655 $13.08, 1654 $18.10, 1660 $40.22, 1668 $56.72. **Sum $242.42.**
- Ours as served for the pairs: `/home/smarton/fasth3/data/t1668/out/fl1668-s/` (json, mp4, frames/*.yuv); raw exports and rows
  under `/home/smarton/fasth3/data/t1668/post/qual/1668-s<seed>/`.
- Task 1668's background rows to quote (S dense role, X the arm, still-rect 16,16,736,592): seed 51 ratio_own 1.379 (swim S
  0.345, X 0.475, MISS); seed 52 ratio_own 0.964 (swim S 0.819, X 0.789, pass, against a cut clip).

## Step 2: rule

`tt-project/t1677/RULE-1677.txt`, written 18:50 EST before any clip, committed before the job was sent.

## Step 3: the job (state below is brought up to date as it moves)

- Lock yyz2-d30u08 at 18:45 EST: held by task 1666 since 18:44 EST, 2 waiting. Occupancy: free. Lane READY, 32 chips.
- Files: `drive_flash1677.py` (driver), `job1677.sh` (lane job body), `chain1677.sh` (chain on the project host).
- Next step: see the end of this file.
