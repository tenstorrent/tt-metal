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

(not submitted yet)

## Next step

After the job: `tt-project/exabox/submit.sh fetch <run>`, then for each of `out_rtprofb`, `out_mprofb`:
`tt-project/harness/bin/fasth3-cpu python3 tt-project/t891/reduce891.py <fetched dir>/out_<arm>` and
`python3 tt-project/t840/table840.py <fetched dir>/out_<arm> --unprof <fetched dir>/out_<rt|base>/results.jsonl`.
Write ANSWER.md from the tables.
