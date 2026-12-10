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
- Design (19:00 EST): the author's arm runs exactly as task 1672 warmed it on the lane: W=`t1672/tree-4bf18ea1f153`,
  B=`t1672/main-87a83b29395d`, TT_METAL_CACHE=`t1672/jit`, TT_DIT_CACHE_DIR=`t1672/dit`, launched with `env -i` (only model and
  cache paths, as `runfl1655.sh`). Consequences: new kernel files land in `t1672/jit` (task 1672's folder, ledger 8768,
  removed by its undo); the driver is copied into the tree's `models/tt_dit/tests/models/minimax_h3/` under a unique name
  for the run and removed after it. No tree file is changed. My files on the lane: `/mnt/raid/smarton/fasth3-d30u08/t1677/`
  (in/, recv/, out/fl1677a/, jobs/<tag>/) and `bin/job1677.sh`.
- The job body writes `t1677/jobs/<tag>/OPENED` just before the driver starts. A send without it is not the job (exit 2, 3, 4,
  75, 76, 77) and the chain sends again with tag `t1677-a<n>`. With it the job is spent: exit 0 DONE, 7 stopped on time, 6
  failed. The body itself refuses (exit 3) when any OPENED or clip json exists.
- Chain (`chain1677.sh`, detached as `chain1677`): prepare (sha256 of pictures and cases checked on the lane), the one job
  under `ttp lock --step test yyz2-d30u08` (budget 570 s), fetch with no lock held (records, then each finished clip's .yuv),
  raw export + bgkept.py through `fasth3-cpu`. State: `/home/smarton/fasth3/data/t1677/chain/` (`job.result`, `jobs-<tag>.log`,
  `lane-jobs/`, `CHAIN-END`), clips `/home/smarton/fasth3/data/t1677/out/fl1677a/`, measure
  `/home/smarton/fasth3/data/t1677/post/{clips,kept}/`.

## Next step (kept current)

1. If the chain is not started: `ttp detach chain1677 --idle-ok "waits on the yyz2-d30u08 lock" --step none -- tt-project/t1677/chain1677.sh`,
   then the ledger entry (`ttp machines change add yyz2-d30u08 ...`, expiry 3 days, undo: rm of `t1677/` and `bin/job1677.sh`).
2. At the wake: read `chain/CHAIN-END`, `chain/job.result`, `chain/lane-jobs/<tag>/flash.log` (a failed job: quote its last 20
   lines and first error line), `post/kept/*.json`, the clip json files (latent_sha256, noise_sha256). Twin: seed 49 latent starts
   a00b0c79 and kept_min 0.62..0.72. `ttp note "FIRST: ..."` with the three kept shares.
3. Pairs for 52 and 51 (author left, ours as served right, labelled, 1280 px; layout of task 1668's `pairmp4_1668.sh`) into
   `/home/smarton/fasth3/private/flash/firstlast-rung-shapes/sweep1668/t1677/`, through `fasth3-cpu`. Look at stills.
4. Step 5 (one line): cost of a CPU render of the official code for this cell, from the records of earlier CPU references.
5. result.json: verdict first line, `message` for the chat, cells, `no_push`; `ttp obligation receipt o569 "<evidence>"`.

## Log

- 18:59 EST: first chain start; prepare refused: the lane's `in/cases.json` (2823 bytes, a69caf23320a, cases ex4, mo, sc1) is not
  the local file (1961 bytes, 7f0e4d9a9d79, cases ex4, mo). The ex4 entry is the same in both (read 19:03 EST). Chain stopped
  by `ttp detach --stop` in the prepare loop: no lock taken, nothing opened. Fix: the chain sends the local cases.json to
  `t1677/in/cases.json` and the job reads that one.
