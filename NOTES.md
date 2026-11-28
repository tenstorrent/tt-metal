# t925 notes (worker hand-off state)

- Step 1 done: `tt-project/t925/LOGTABLE.md` (project branch, a94c51b931f): stage table from job 927 and #875's logs.
- Step 2 running: chain `chain925` (detached from run 3334; log `tt-project/state/runs/3334/chain925.log`,
  rc file beside it, job list `tt-project/t925/chain925.jobs`, state `tt-project/t925/chain925.state`).
  One blx04 broker job (`run925.sh time`, at most 600 s, preemptable), a second only on exit 7 or a preempt.
  Records: `/home/smarton/fasth3/data/t925/out/<cell>/results.jsonl` (cells c8, c4, switch, more), job log
  `/home/smarton/fasth3/data/t925/out/batch-time/run.log`. End marker: `/home/smarton/fasth3/data/t925/chain.done`
  (exit code inside; 0 = every cell done).
- Read the records with `tt-project/t925/table925.py timeline|parts|clips <results.jsonl>`.
- Next: per-part table (LOGTABLE.md + spans), cuts (text-embedding reuse first), gap-table rows in
  `tt-project/t879/GAP.md` (rebuild with `md2html.py`), result.json with `message`.
- Device plan stated by note: at most 3 jobs, 30 box-minutes.
