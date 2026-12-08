# Task 1480 notes (read first each run)

Head dip on ErosMax two passes: does the dip stay or come and go under small changes of the start noise (one blx04
job), and which start-picture hold avoids repeated frames on a pan (records). no_push: measurement and records only.

## State (run 5454, 2026-12-07 PST)

- Step 1 done 20:55 PST: Addendum 14 appended to `/home/smarton/fasth3/private/head-dip/RULE.txt` before any render
  (file sha256 after the append 2491bff8cea0...; `RULE.txt.sha256` beside it is the original rule's hash and is not
  touched by addenda).
- Step 2 (records): no hold variant reads D under 3 px on all three seeds with no repeated frame on the pan.
  Rows (D at seeds 44 | 42 | 43, s a clip; pan ex2 near-copy frames, frames 1-12 | 13-end, seeds 44, 43, 42):
  S as served 15 | 0 | 9, 14.25 s; pan 0|0 at all seeds.
  B1 1 | 0 | 0, 13.86 s; pan s44 1|7 (frames 1; 13 25 37 49 169 217 229), s43 1|0 (frame 2), s42 1|0 (frame 1).
  B6 3 | - | 0 (seed 42 not rendered), 16.91 s; pan s44 1|8 (1; 13 25 37 49 169 181 217 229), s43 1|0 (2), s42 1|0 (1).
  B7 10 | 0 | 6, 14.89 s; pan s44 1|0 (frame 1), s43 0|0, s42 0|0.
  B8 13 | 0 | 9, 14.02 s; pan s44 0|0, s43 1|2 (2; 15 27), s42 0|0.
  K 17 | - | 9 (job 706, S 15 | 9 beside it), 13.7 s; no pan clip, seed 42 not rendered.
  Not holds: P one pass LCM 1 | 0 | 0, 17.29 s, sign shimmer 2.03 against 0.35, pan s44 1|0, s43 1|0; A 7 | 0 | 5, 18.28 s.
  Sources: `/home/smarton/fasth3/private/head-dip/t1431/rows-ErosMax.txt`, `t1459/rows-ErosMax.txt`, t1462 job 706.
- Step 3 design: job 706's exact combination (tree copy of 1159a1ab1349 = ltx-rt 9ef37adb150f plus the hold switch,
  default off; build worktree `tt-project/worktrees/t1442-build` (74d30a3909cd); kernel cache and weights cache of task
  1431 under `/home/smarton/fasth3/data/t1431`). S read 15 | 9 with it in job 706. My data: `/home/smarton/fasth3/data/t1480`.
  Scripts here are task 1462's with the names changed; the driver adds the start-noise change in its `draw` wrapper.
  Depends on blx04 ledger entries 8048 (t1431 data), 7947 (t1442-build) and 7963 (t1140-land link) staying until the job ends.

- Step 3 prepared (21:03 PST): data folder staged by `prep1480.sh` (blx04 ledger entry 8148, undo `rm -rf
  /home/smarton/fasth3/data/t1480`, ends 12-11 21:01 PST). Plan in `plan.txt` (10 tokens, label `v1tp`, clips
  `v1tp-ex4s-10-f8-2p-s44[-p1a|-p1b|-p3a|-p3b]` and the same at s43). Driver: token suffix `-p<1|3><a|b>`,
  `change_start_noise()` on the request's first draw only (g seed 148000000 + 100 seed + k), recorded in each clip's json
  as `start_noise_change` (corr, std, the unchanged draw's hash). CPU checks passed: `run1480.sh v1tp check <plan> -`
  and `T1480_COLLECT=2` (plan check: corr 0.99995 at 1 %, 0.99955 at 3 %, std kept, eight different g).
- After the job: `post1480.sh v1tp` (the chain runs it) exports each clip, writes
  `/home/smarton/fasth3/private/head-dip/t1480/job/rows1480.json`, the sheet `look-head-f0-8.jpg` and `look-<cell>.jpg`.
  Open the crops FIRST, then `python3 -I t1480/judge1480.py <rows1480.json>` (base check: job 706's first-draw hashes,
  D 10..16 at seed 44 and 6..12 at seed 43; else stop: the driver differs from serving).

- Step 3 launched (21:06 PST 12-07): dry starts passed on CPU (`check`, `T1480_COLLECT=1` collect-only, `T1480_COLLECT=2`
  plan check; look1480.py and judge1480.py read job 706's two exports as D 15 and 9 with job 706's hashes). Chain `ja`
  runs detached (`ttp detach chain1480`, driver pid in `ja.pid`, state `ja.state`, log `ja.log`; cap 1 job, max 1 job).
  Its submit is refused while sulphur holds blx04 (`/home/smarton/sulphur/ltx-server/tt-project/state/holds/blx04.test-hold`,
  sulphur task 9560, set 20:37 PST, expires 02:37 PST 12-08 unless lifted earlier): users first, the chain retries
  every 60 s by itself and submits ONE 600 s preemptable job when the hold lifts. No job id yet.

- Run 5473 (21:45 PST 12-07, woken by the host reboot of 21:36 PST: the broker power-cycled blx04 for one chip off
  the fabric). Nothing had been submitted before it: the old driver was refused 24 times (sulphur's hold, then the
  broker's recovery) and died with the host; its EXIT trap left `ja.done` at 0 (set aside as `ja.done.reboot-2136`).
  Fixed in `chain1480.sh` (a killed driver writes no end marker, commit 19aca6ea6fc4). CPU dry starts passed again
  (`check`, `T1480_COLLECT=1`, `T1480_COLLECT=2`). Chain ja relaunched 21:47 PST: `ttp detach chain1480 --resumable
  --idle-ok ...` in run 5473 (driver pid in `ja.pid`; keys continue at `ja.2`). Submit still refused, exit 75: sulphur's
  hold file stands (task 9560, queued again after the reboot; expires 02:37 PST 12-08 unless lifted earlier). The chain
  retries every 60 s and submits ONE 600 s preemptable job when the hold lifts. No job id yet.
- Run 5483 (22:16 PST 12-07). Chain ja had submitted blx04 job 985 at 21:59 PST; it started 22:13 PST and FAILED
  after 15.3 s (exit 6, `T1480_PYTEST_FAIL v1tp rc=1`), no model load, 0 clips. Log
  `/var/log/tt-device-broker/2026-12-08_055919_985.log`; first error: `ValueError: no MiniMax-H3 preset for mesh shape
  (1, 32) on Blackhole; known Blackhole shapes are (4, 8), (4, 32)` (pipeline_minimax_h3.py:669). Cause: MY driver, the
  `GALAXY_MESHES[:1]` parametrize decorator sat on `change_start_noise` instead of `test_t1480`, so the fixture opened
  the default 1x32 mesh; the collect-only dry start still passed. Box healthy after it (32/32 chips, no reset).
  Fix: commit e206385f3cee (decorator on the test; `run1480.sh` collect step refuses a test id with no `4x8`). The
  three CPU dry starts pass (`test_t1480[NOTSET-4x8]`). Resubmitted as chain **jb** (`T1480_CAP=2`, max 1 job; job 985
  made no measurement): `ttp detach chain1480b` in run 5483, blx04 job **990** submitted 22:21 PST, 600 s preemptable,
  third in line behind FastH3 jobs 988 and 989 (task 1474). This is the task's one rate job; no other is submitted.

## Result (run 5492, 2026-12-07 23:15 PST): task done, nothing left to run

Job 990 (the one rate job; submitted 22:21 PST 12-07, ended 22:38 PST, completed, exit 0, 231 s; post step rc 0).
Crops opened first (`look-<cell>.jpg`, sheet `look-head-f0-8.jpg`), then
`python3 -I tt-project/t1480/judge1480.py /home/smarton/fasth3/private/head-dip/t1480/job/rows1480.json`.

D px, export | lossless (duck = 3 px or more):

| seed | unchanged | 1 % a | 1 % b | 3 % a | 3 % b | outcome by Addendum 14 |
|---|---|---|---|---|---|---|
| 44 | 15 \| 15 (known 13) | 16 \| 16 | 15 \| 15 | 17 \| 17 | 12 \| 12 | fixed |
| 43 | 9 \| 9 (known 9) | 10 \| 10 | 9 \| 9 | 12 \| 12 | 12 \| 12 | fixed |

- Base check met at both seeds (start-noise hashes of job 706; D within 3 px of the known value). No warnings.
- Crops agree with the rows: all 10 clips duck. Seed 43's two 3 % clips move the arms another way (a different
  sample) and the head still sinks 12 px.
- dy rows: the dip is the front of a larger move: down 15 px (s44) / 9 px (s43) by frame 4, then up to -24 / -22 px by
  frames 10-12.
- Limit found in the code after the job (`models/tt_dit/pipelines/minimax_h3/scheduler.py`, `lcm_step` and
  `lcm_noise_generator`): the LCM step replaces the noise after every forward with a fresh draw from a second
  generator seeded seed + 1. Those draws were the same in all 5 clips of a seed. The start noise acts only through the
  first forward's estimate. So the rows say the dip survives 1 % and 3 % changes of the first draw; they say nothing
  about a change of the step noise.
- The one next check the rows point to (named, not queued, in the hand-off's follow-ups): the same clips with the LCM
  step noise redrawn and the start noise kept.
- Hold variant recommended: none (step 2 rows above).
- Notes sent: `ROWS head-dip hold variants` (run 5454), `ROWS head-dip rate 1/2` and `2/2` (run 5492).
- Disk: the ten `.yuv` dumps (3.76 G) and the data folder `/home/smarton/fasth3/data/t1480` are deleted; blx04 ledger
  entry 8148 is closed. Kept: rows, sheet, 10 crops, 10 exported clips and `records/` (clip records, job logs) under
  `/home/smarton/fasth3/private/head-dip/t1480/job/`.
- Nothing of mine runs (chain driver pid 3781114 has exited). No further device job.
