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

## Next step

(21:03 PST) Run the collect-only dry start (`T1480_COLLECT=1`), killscan, box health, then launch the chain:
`ttp detach chain1480 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1480/chain1480.sh ja v1tp "$(cat tt-project/t1480/plan.txt)" - 1`
(one 600 s preemptable job, never 1200, no second job). Then hand off `waiting` on `probe1480.sh ja`.
