# Task 1847: Flash 4-step text jobs, first forward at two-thirds size as a per-job key

State at 22:12 PST 12-13 (run 7214, after the 3rd compaction).

## Done
- Code commits to land (base origin/ltx-rt 721c4cfd08d2):
  - 7bc2bd60a895: cherry-pick of e22a55b68f4d (Flash asks its last low-res forward for the grid's own endpoint).
  - 616ae9fff066: Flash `_lowres_stage` override: a low-res first stage only on a text job of 4 forwards.
- Keys (existing ones, read per job from the environment): `MINIMAX_H3_FLASH_STEPS_JOB=4`,
  `MINIMAX_H3_LOWRES_STEPS=1`, `MINIMAX_H3_LOWRES_SCALE=2/3` (upscale bicubic by default).
  Off: keys unset or `MINIMAX_H3_LOWRES_STEPS=0`. Guard: start picture, last picture, reference or 6 forwards
  run full size whatever the keys say (request or worker).
- CPU tests (scratch/cpu-test.sh, build 7521c0d87053): 7 new cases pass on head; 6 of 7 fail on 721c4cfd08d2
  (the one that passes is the text positive control); both full files on head: 285 passed.
- Commit made with `SKIP=check-models-do-not-import-tests` (hook fails on origin/ltx-rt in an LTX file).

## Coordinator update 22:10 PST
- The note to sulphur goes as `ttp note --reply aa90276752852ba1`, answering four points: key name and values,
  the ltx-rt commit, the exact serve line, which other keys go beside it (MINIMAX_H3_FLASH_STEPS_JOB=4 yes;
  H3_SOL_DENSE_JOB=1 not needed from fd342a5f7f68 on).
- Broker job: the broker command ends 0 for the job script's own stop codes (75, 7; true code in an rc file);
  holder check reads only the head of each command line. Pattern: project-root commit 2332a72cf86b.

## Next
1. Device check on yyz2-d30u08 through its broker (drivers from tt-project/t1842, t1839, t1815):
   stage tree-616ae9fff066 with --link-dest against tree-721c4cfd08d2, ledger entry, one job at -t 600.
   (a) text s42 with keys = task 1839's arm clip; (b) text s42 no keys = its twin; (c) first + last s42 with keys =
   the twin of record; (d) voice reference with keys = without.
2. `ttp checks --target origin/ltx-rt`, `ttp slop`, ponytail review.
3. Land branch off origin/ltx-rt with the two code commits, `ttp push --detach`; landed note, serve line,
   reply to sulphur, SENT note, obligation receipt o917.

## 22:16 PST device-check plan (nothing sent yet)
Code commits to land: 7bc2bd60a895 + 616ae9fff066 (head cb257bf8e8a7 is notes). CPU tests done (see above).
Box yyz2-d30u08, T=/mnt/raid/smarton/fasth3-d30u08. Two broker jobs (-t 600 --preemptable, budget 570, command ends 0 for 7/75,
true code in an rc file; holder check reads only the head of the command line; pattern root commit 2332a72cf86b):
- Job A (a,b,c): my job1847.sh runs t1839/drive1839.py (-k test_t1205) with job1839.sh's BASE+RUN+EXTRA env (served, flash;
  H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=1 H3_SOL_DENSE_LAYERS=0), label t1847-served, plan
  st1s-n243-f4-t-s42-d3,st1s-n243-f4-t-s42-d3-r,ex4s-n243-f4-e-s42-d3,ex4s-n243-f4-e-s42-d3-r. Compare `frames_sha256` in each
  clip's .json against records: $T/t1839/out/t1839-served/t1839-served-st1s-n243-f4-t-s42-d3{,-r}.json (copies on blx04:
  /home/smarton/fasth3/data/flash-4step-twothirds/out/t1839-served/), $T/t1815/out/t1815-served/t1815-served-ex4s-n243-f4-e-s42-d3.json.
- Job B (d): copy of t1842 job1842.sh/drive1842.py, new arm c4r = c4 + MINIMAX_H3_LOWRES_STEPS=1 MINIMAX_H3_LOWRES_SCALE=2/3
  MINIMAX_H3_FLASH_STEPS_JOB=4, pair_c4=$T/t1842/out/tree-721c4cfd08d2/c4 (row "sha" + _against compare).
- Tree: stage $T/tree-616ae9fff066 with rsync --link-dest against $T/tree-721c4cfd08d2, COMMIT file; ledger entry
  (`ttp machines change add yyz2-d30u08 ... --undo ...`). Before each submit: HOLD, `ttp occupancy yyz2-d30u08 --step test`,
  `bin/fasth3-warm-cover yyz2-d30u08` exit 0. After each job: `bin/fasth3-box-hours add yyz2-d30u08 1847 <s> <what>`.
- Meanwhile: `ttp checks --target origin/ltx-rt`, `ttp slop`, opus ponytail review of origin/ltx-rt..616ae9fff066.
- Then: land branch off origin/ltx-rt (2 code commits), `ttp push --detach`, landed note, serve line, reply to sulphur
  (`ttp note --reply aa90276752852ba1`), SENT note, `ttp obligation receipt o917`, result.json.

## 22:22 PST state (5th compaction)
- 22:18 PST update: the device check goes through the **yyz2-c21u08 broker** (lane folder /mnt/raid/smarton/fasth3-c21u08;
  kits of today's jobs there: tt-project/t1840, tt-project/t1844 `run1844.sh` + `job1844.sh`), not yyz2-d30u08.
- Hashes of record (yyz2-d30u08, frames_sha256 in each clip's .json): text s42 twin fdf46a3ce7ed3b92, text s42 arm (-r)
  37c58aa1d12ec6e5, first + last s42 twin 54cdbd1e6dfff0cf, first + last old arm with the low-res stage 489822b7f988e779
  (the guarded clip must equal the twin, not this).
- Plan for the job (arm abc, driver drive1839.py, -k test_t1205, served + flash env of job1839.sh):
  wst1s-n243-f4-t-s42-d3,st1s-n243-f4-t-s42-d3,wst1s-n243-f4-t-s42-d3-r,st1s-n243-f4-t-s42-d3-r,wex4s-n243-f4-e-s42-d3,ex4s-n243-f4-e-s42-d3,ex4s-n243-f4-e-s42-d3-r
- Check (d): drive1842.py arm c4 with the keys at worker level against arm c4 without (same box).
- Broker: -t 600 --preemptable, broker command exits 0 for 0/7/75 (true code in an rc file), warm-cover before submit.
- Not started yet: tree staging, ledger entry, ttp checks, slop, ponytail review, land, serve line, reply to sulphur
  (ttp note --reply aa90276752852ba1).

## 22:41 PST state (7th compaction)
- Kit committed e5d38912dfdd: tt-project/t1847/{job1847.sh,run1847.sh,send1847.sh,drive1847.py,cases1847.json,tasks/}. Box folder /mnt/raid/smarton/fasth3-c21u08/t1847 (ledger #10238 on yyz2-c21u08).
- Device check ran: broker job 010 on yyz2-c21u08, tree 616ae9fff066, build a29b7b89691c, 22:31:15-22:34:16 PST, 180 s, load1 31.68 -> 28.78, 32 chips at 800 MHz at both ends.
  - (a) text s42 with keys: 37c58aa1d12ec6e5, buckets [33536, 73728], 8.547 s = task 1839's arm clip. PASS
  - (b) text s42 no keys: fdf46a3ce7ed3b92, buckets [73728], 10.023 s = its twin. PASS
  - (c) first + last s42 with keys: 54cdbd1e6dfff0cf, buckets [77824], 10.431 s = same job without keys (54cdbd1e6dfff0cf, 10.845 s) = twin of record. PASS
  - (d) not run: no reference weights on yyz2-c21u08 (spec's condition not met).
- The job script ended 6: its own rows check flagged clip t1847-served-ex4s-n243-f4-e-s42-d3-r (the guarded first + last clip with the keys: the driver expected a low-res forward, it ran 4 full-size forwards, as the guard intends). pytest inside: 1 passed. run1847.sh did not map 6 to 0, so the broker saw a failed job: broker's own health gate reset the mesh (job 012) and held the box 158 s (job 014, "device RECOVERED, hold ended" 22:37:27 PST). Box is at 32 chips, queue empty at 22:39 PST. Fix before any re-send: run1847.sh maps 6 to 0 (true code stays in the rc file).
- Review (opus): pass. Nit 1: guard comment must say why. Nit 2: test_lowres_steps_minimax_h3.py lines 1042-1045 repeat existing checks: delete. Nit 3 (follow-up): pipeline_minimax_h3_turbo.py:319 HyperFlow endpoints.
- ttp slop clean on 616ae9fff066. origin/ltx-rt still 721c4cfd08d2 at 22:40 PST.
- Updates 22:28 PST: chip fault on c21u08 reported (read broker status before any job; fewer than 32 chips or held -> d30u08; no reset, no retry loop). Order o919 (Quad's reboot for tt-kmd 2.13.0): task holds a box only inside one broker job of about 3 min that resumes per clip; say so in the hand-off.

## Next (exact)
1. Nit-fix code commit on top of 616ae9fff066 (history order: put it before the notes commits on the land branch), CPU tests via scratch/cpu-test.sh.
2. Re-run the device check on the new head (new tree/env/label ending -served; run1847.sh maps 6 to 0), else say the landed head differs from the checked one by a comment and deleted test lines.
3. Land branch off origin/ltx-rt with only the code commits; ttp push --detach; then landed note, serve line, reply `ttp note --reply aa90276752852ba1`, SENT note, `ttp obligation receipt o917`, tp-commit --check, result.json.
