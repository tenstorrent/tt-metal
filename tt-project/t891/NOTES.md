# t891: profile marks inside the sparse ring balance kernel (o93, follow-up of #872)

Question: what is the 1.13 ms "balance pre-pass" of the sparse op's mask pass made of, and why does the unit
table arrive 0.77 ms later on chips that swap rows: planning, the cost exchange between chips, or contention
with the swap's sends. Decides what a plan cache can skip.

## What exists (17:55 PST 11-27)

- `prof891.py`: puts the marks on a kernels folder that already has #840's marks. Balance kernel: e0-e15
  (one at the end of each stage up to the unit-table release), f0-f5 (the import and return waits after it),
  slot 32 = `swaps_here`. Reader: slot 32 = start and end of its wait for the unit table. The header of
  `prof891.py` lists each mark.
- Mark patch as commits (local branch, never pushed): `ttp/t891-balance-marks` = ab241af9c05 (t891's marks) on
  f1aaf39cea6 (#840's marks) on origin/ltx-rt d7b4928b5cae.
- Kernel packs: `/home/smarton/fasth3/data/t891/pack/{rtprofb,mprofb,rtprofb2,rt,base}`, archive
  `/home/smarton/fasth3/data/t891/kern891.tgz`. rtprofb = ltx-rt kernels with all marks, mprofb = main's
  ce7d111b5cdd kernels with all marks (the op #872's split is from), rtprofb2 = ltx-rt without the gather
  marks (only if rtprofb gives no row), rt and base = unmarked.
- `exa891.sh`: the exabox job (from #840's exa840.sh). Units in order: rtprof, mprof (profiles, 450 s cap
  each), rt, base (unprofiled, 300 s cap each, only in the time left). Cases `sparse:sol:s5l24,kept:diag`,
  rows 9600:73419. Exit 0 when at least one profile unit has its rows.
- `reduce891.py`: reads the job's CSVs (uses #840's reduce840.py), writes `reduced.json` (for table840.py)
  and `balance.json`, prints the mark intervals split by chips that swap and chips that do not.

## Plan

1 exabox job, at most 27 box-minutes, both ops on one node:
`tt-project/exabox/submit.sh /home/smarton/fasth3/data/t891/wt/t767 tt-project/t891/exa891.sh --tree2
/home/smarton/fasth3/data/t891/wt/t764tip --time 27 --with kern891.tgz --with masks767.tgz --with
test_t840_profile.py --with mkroot840.py --name t891-balmarks`

## Job

Run `t891-balmarks-1128T015503` (submitted 17:57 PST 11-27, 27 min limit), files on exabox under
`/data/smarton/fasth3/runs/t891-balmarks-1128T015503`.

| Slurm job | node | start to end (PST 11-27) | what |
|---|---|---|---|
| 242319 | bh-glx-120-a07u02 | 17:57:38 to 17:57:48 | wrapper's chip check failed: 8 of 32 chips read 0xffffffff; exit 30, device not opened, nothing measured. The wrapper marked the node unfit (nodes/bh-glx-120-a07u02.bad, skipped 12 h) and resubmitted by itself |
| 242320 | asked bh-glx-120-a06u08 | pending at 18:00 | the same job (the wrapper's "run2"); this is the one profile job |

Status: `tt-project/exabox/submit.sh status t891-balmarks-1128T015503` (0 ended, 1 queued or running).
What the result means: `exa891.log` ends with `job ... ends: done [...] failed [...]`. `done.rtprof` = the ltx-rt
profile has both cases, `done.mprof` = main's. `done.rt`, `done.base` = the unprofiled rows of the same node (if
missing, use #840's unprofiled 13.212 and 11.782 ms from node a06u08 and say so). If no `done.*prof`: quote the
last 20 lines of `out_rtprofb/run.log` and its first error line; a kernel compile error in the marks means a fix
in `prof891.py` and a second job.

## Next step

After the job: `tt-project/t891/finish891.sh` (the waiting hand-off's `on_pass_cmd`; safe to rerun) fetches the
run to `/home/smarton/fasth3/data/exabox/t891-balmarks-1128T015503/`, runs `reduce891.py` and #840's
`table840.py` on each profile arm and prints the paths: `out_<arm>/balance.txt` (mark intervals, chips that swap
against chips that do not, per-chip rows for sol:s5l24), `out_<arm>/table.txt` (#840's buckets). Read both for
`out_rtprofb` and `out_mprofb`, then write ANSWER.md: intervals beside #840's/#872's buckets, the answer
(planning, exchange or contention), what a plan cache skips, ab-check against #773 and #873
(`fasth3-reconcile bucket`), the reconcile and gap lines. Then remove the two worktrees under
`/home/smarton/fasth3/data/t891/wt/` and record the o93 receipt.

At 18:05 PST: job 242320 still pending, a06u08 usable but 3 jobs ahead of it.
