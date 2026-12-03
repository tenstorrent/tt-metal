# Task 1247 notes (checkpoint of run 4555, 10:25 PST 2026-12-03)

## Done
- Step 0: spend note ($224.03 on the line before this task).
- Step 1: RULE.txt, commit e8c888e961e4 (never changed; a later remark goes below its last line, dated).
- Step 2 (CPU): labels.txt (466b756a83db), cpu1247.py / .json / .txt (6696b8843e92). Result: NO GO. No chooser form
  separates (margins: c1-32 -0.290, c1-16 -0.368, c2-32 -0.413, c2-16 -0.524; +0.10 needed). So arm P (per-scene
  reference) is not rendered; arm G (reset when far, `mrlev085`) is the one chain.
- Step 3 launched 10:03 PST: detached chain `chain1247` (pid 2240940, run folder of run 4555) submitted blx04 job 471
  (7 clips, lxhc-ex6_mrlev085-k2..k8, seeds 45-51, clip 1 = lxhc-ex6_a-k1 copied from task 1226). Job 471 was still
  queued at 10:22 PST behind other tenants' jobs.
- Step 4's script fold1247.py is written and checked on chains B and C (rows.json; D rows match the rows on record).
  labels-g.txt holds the clip-8 labels of B and C (both building), commit 2301cafc0a84.
- Ledger: #7203 (data folder), #7204 (report files).

## Order 2848 (coordinator update 10:15 PST 12-03)
The user's urgent jobs go ahead of ours. `blx04-submit.sh` now exits 75 on a new submit until
`/home/smarton/fasth3/private/urgent-2848-submitted` exists or 11:45 PST 12-03 has passed (commit b1bebd9705dc).
The running chain calls that script fresh for each submit and retries a refused one every 60 s, so it was not
stopped. Job 471 was already in line and stays; nothing was cancelled.

## Where the chain's outcome is
- rc file: `tt-project/state/runs/4555/chain1247.rc` (absent while it runs); log `tt-project/state/runs/4555/chain1247.log`.
- In this folder: `chain1247.results` (one line per job end), `chain1247.ran` (job ids), `chain1247.done` (rc).
- rc 0: all 8 clips kept. A job that ends with exit 7 kept part of its plan; the chain submits one more job for the
  rest (cap 4 jobs, 40 box-minutes in all). 16/17: a cap reached. 13: its check failed. 99: device fault, no retry.
  1: a job failed: quote the last 20 lines and the first error line of `/var/log/tt-device-broker/*_<id>.log` and of
  `/home/smarton/fasth3/data/t1247/out/lxhc/run.last.log` before naming a cause.
- If the chain cannot render the 8 clips inside the caps: hand off what the CPU step shows (spec's stop condition).
  No second chain, no other arm.

## Exact next step (step 4, CPU only, all through `tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t1247/fold1247.py <cmd>`)
1. `export` (client export of clip 8 into `/home/smarton/fasth3/data/t1247/tmp/chainmeas`).
2. `lasts G`, look at `/home/smarton/fasth3/private/lx-chain-runaway/t1247/sheets/t1247-G-lasts.jpg`, append chain G's
   labels (clips 2-8) to labels-g.txt and commit, before any G number is read against a clause.
3. `measure G`, `table`, `guard`, `sheets`, `pair`.
4. The look by RULE.txt section d: d1 = no ex6 clip visibly soft beside B's clip of the same number (S4: whole frame
   and 1:1 crops of last and middle frames; first pass only orders the look); d2 = cited from task 1244 (7 of 7 ex4
   frames identical). S2, S3, S5 are rows beside B and C, not part of the pass line. The guard is not a remedy.
   An AI reads stills; nobody watched the motion.
5. Delete the `.yuv` dumps of clips 2-8 once export and rows exist (the folder stays under 5 G).
6. Step 5: a new section in `/home/smarton/fasth3/private/lx-chain-runaway/REPORT.md`, one `ttp note --to sulphur`
   (rows as data, under 4,000 characters, ends with the AI tag), o413 receipt, result.json (lines P, C, R, E6, G, N, X,
   then the line's spend).

## Run 4568 (10:33 PST 12-03): second order-2848 update
- The hold file `/home/smarton/fasth3/private/urgent-2848-submitted` exists since 10:24 PST: the submit hold is over.
- Coordinator update of 10:32 PST: the split task of order 2848 may cancel our queued job. A job of ours cancelled in
  the queue and listed in `/home/smarton/fasth3/private/urgent-2848-pulled.txt` is no failure, no result and no try
  (not counted in the 4 jobs); the same job is resubmitted unchanged. `chain1247.sh` already does exactly that
  (a "cancelled in the queue (no try)" line in `chain1247.results`, then a fresh submit; `.ran` is not touched).
- `note-pull.sh` (detached as `note-pull` in run 4568, pid 2711695) writes the one `ttp note` line per pulled job
  and ends when `chain1247.done` exists. Ids it noted: `chain1247.pull-noted`.
- At 10:32 PST job 471 was first in line behind job 470; it started running at 10:33 PST, never cancelled.
- Next step is unchanged: the "Exact next step" section above, once `tt-project/state/runs/4555/chain1247.rc` exists.
