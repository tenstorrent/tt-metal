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

1. DONE 19:00 EST: chain started detached as `chain1677b`; ledger entry 8784 on yyz2-d30u08.
   Wait check: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/6436/chain1677b.rc`
   (log `tt-project/state/runs/6436/chain1677b.log`; the first try's `chain1677.rc` is not the one to wait on).
2. At the wake: read `chain/CHAIN-END`, `chain/job.result`, `chain/lane-jobs/<tag>/flash.log` (a failed job: quote its last 20
   lines and first error line), `post/kept/*.json`, the clip json files (latent_sha256, noise_sha256). Twin: seed 49 latent starts
   a00b0c79 and kept_min 0.62..0.72. `ttp note "FIRST: ..."` with the three kept shares.
3. Pairs for 52 and 51 (author left, ours as served right, labelled, 1280 px; layout of task 1668's `pairmp4_1668.sh`) into
   `/home/smarton/fasth3/private/flash/firstlast-rung-shapes/sweep1668/t1677/`, through `fasth3-cpu`. Look at stills.
4. Step 5: DONE (line below), goes into the hand-off as cell `cpu-cost`.
5. result.json: verdict first line, `message` for the chat, cells, `no_push`; `ttp obligation receipt o569 "<evidence>"`.

## Step 5: cost of a CPU render of the official code for this cell (sized 19:05 EST, nothing started)

About 14 h per clip on yyz2-c21u08 (24 threads, fp32, peak about 175 GB of memory): scaled from task 1542's LightX2V
first + last clip of the same length and token count (243 frames, 1344x768, 4 forwards: started 00:56 EST, forwards ended
03:16 / 05:22 / 07:31 / 09:34 EST, about 125 min each, decode under 1.7 h; `tt-project/t1542/NOTES.md` lines 286-303).
6 forwards: about 2.3 h + 5 x 2.1 h + 1.5 h decode. Flash itself was only timed shorter: 124 frames, 25.9 min a forward on
yyz2-c28u02 (task 1446, `tt-project/t1446/NOTES.md` lines 96-97). Three clips (49, 52, 51) would be about 42 host hours.

## Log

- 18:59 EST: first chain start; prepare refused: the lane's `in/cases.json` (2823 bytes, a69caf23320a, cases ex4, mo, sc1) is not
  the local file (1961 bytes, 7f0e4d9a9d79, cases ex4, mo). The ex4 entry is the same in both (read 19:03 EST). Chain stopped
  by `ttp detach --stop` in the prepare loop: no lock taken, nothing opened. Fix: the chain sends the local cases.json to
  `t1677/in/cases.json` and the job reads that one.
- 19:00 EST: chain restarted detached as `chain1677b` (pid 3283478). 19:00:35 EST prepared (driver, job body, input check on the
  lane), send 1 (`t1677-a1`) asks for the lock yyz2-d30u08. Ledger 8784 (my files on the lane, undo: rm of `t1677/` and
  `bin/job1677.sh` in the lane folder, 3 days).
- 19:05 EST: the lock is held by Quad task 15554 (job b6smoke3) since 18:59 EST, my send waits with 1 ahead. Nothing opened.
  Hand-off `waiting` on the chain's rc file.
- 19:06 EST: `pairs1677.sh <seed>...` written and tried on a 1 s test pair (1280x1156, labels read); `onpass1677.sh` runs it
  for 52 and 51 into `.../sweep1668/t1677/` (log and still sheets `/home/smarton/fasth3/data/t1677/post/pairs/`). It is the
  wait's `on_pass_cmd`; if `pairs.log` is missing at the wake, run `tt-project/t1677/onpass1677.sh` by hand.
- 19:10 EST: the hand-off's `on_pass_cmd` was refused (an on-pass step must itself write a done hand-off; this wake needs a
  read and a verdict). It is dropped: at the wake run `tt-project/t1677/onpass1677.sh` by hand (pairs of 52 and 51), then
  read `/home/smarton/fasth3/data/t1677/post/pairs/pairs.log` and the still sheets. Wait check unchanged (the rc file of
  chain1677b under run 6436).

- 19:09-19:13 EST: the job ran (tag t1677-a1, rc 0, 3 clips in 202 s, device closed). 19:15 EST chain ended: fetched and measured.
- 19:20 EST (wake, run 6445): read. Twin passes (latent a00b0c79c6806bef, kept_min 0.673, same noise). Seed 52 kept_min 0.172
  LEAVES, seed 51 0.313 LEAVES; both final latents equal ours with the author's two settings. Rows and verdict:
  `RESULT-1677.txt`. Pairs made with `onpass1677.sh` (s52, s51 in `.../sweep1668/t1677/`, README.txt beside them); still
  sheets read. The driver copy is gone from task 1672's tree (checked over ssh); my lane files stay under ledger 8784 (3 days).

## State: FINISHED (19:25 EST 12-09). Nothing runs; no next step. A tenth task of this line needs a new written go.
