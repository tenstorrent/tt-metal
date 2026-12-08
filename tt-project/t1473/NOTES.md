# Task 1473: HyperFlow Flash timings with the author's own branch and bench test

State at 20:10 PST 12-07 (run 5427). Read this first; do not redo finished steps.

## What is done

- Step 1: his bench test is read: `/home/smarton/fasth3/private/flash/timings/BENCH-author.txt`.
  - His committed test passes no sparse setting to the pipeline, so as committed it runs **dense**. Sparse attention
    is chosen only by the constructor argument `vsa_config`. Our sparse arm is his test unedited plus that one
    argument (sparsity 0.9, the value of his other tests): name this in every row.
  - His id collects on our tree as `test_flash_bench[blackhole-4x8]` in a device job and as
    `test_flash_bench[NOTSET-4x8]` where no device is visible (conftest puts the box's arch in front). The plugin
    keeps the row whose id has the part `4x8`; `run1473.sh` names no bracket.
  - His assets and cases file are not on the box: ours stand in (`/home/smarton/fasth3/data/t1473/cases.json`,
    ex4 start and last picture; copy in `private/flash/timings/cases-standin-1473.json`).
  - His build-time warm-up is switched off (it does not fit a 600 s job); his per-cell warm call still runs.
- Step 2: the rig, all in this folder:
  - `plug1473.py`: pytest plugin (side records, time checks, the sparse argument, resumable weight-cache write).
  - `run1473.sh <commit> <sparse|dense> <budget|check|collect> <seconds>`: one broker job. Exit 0 = these cells
    have their timed runs, 7 = more to do (the next job goes on from his jsonl).
  - `blx04-submit.sh <spec>`: the template's submit, names changed.
  - `chain1473.sh <name> <arm> <seconds...>`: one job at a time, `chain_job` state in `<name>.state`.
  - `rows1473.py <data folder> <out folder>`: rows beside his table, split, reconcile and gap lines, the note
    parts and the chat text. Standard library only.
  - `wait1473.sh <1|2>`: the model-free wake check.

## What runs

Two chains, started again 20:01 PST 12-07 with `ttp detach` (logs `s1473.log`, `d1473.log` in run folder 5427):

- `s` = `chain1473.sh s sparse 10 5 15` (keys from s.2; first job: blx04 job 774, place 6 in line at 20:01 PST)
- `d` = `chain1473.sh d dense 10 5 15` (keys from d.2; first job: blx04 job 775, place 7 in line)

First start, 19:38 PST (run 5398): jobs 763 (sparse) and 764 (dense) waited 995 s, ran 5.5 s and ended exit 4
with no test run: `ERROR: not found: ...test_bench_flash_minimax_h3.py::test_flash_bench` after `collected 0
items`. Cause: the job asked for id `[NOTSET-4x8]`, which exists only where no device is visible. Fixed in
commit f5bf248e8c35 (plugin keeps the `4x8` row; checked with `T1473_COLLECT_ARCH=blackhole bash run1473.sh
<sha> sparse collect 10`: 1 of 4 collected). Nothing past collection has run on the device yet: the weight
leaf write, the warm calls and the timed runs are unproven, and an arm's first job may end exit 7 (more to do).

Files of a chain `<n>` in this folder (untracked on purpose): `<n>.state`, `<n>.log`, `<n>.results` (one line per
job, in PST), `<n>.ran-<seconds>` (job ids), `<n>.seg-<seconds>.done`, `<n>.done` (the chain's exit: 0 = all
cells timed), `<n>.refused`, `soft-<arm>` (a timed run compiled programs after the warm call, so later jobs
record the misses and do not raise his assert: say so in the rows), `note-<part>.posted`.

Data: `/home/smarton/fasth3/data/t1473/out/<arm>/bench/fl2va.jsonl` (his records), `out/<arm>/side/` (ours:
`events.jsonl`, `warm.jsonl`, `prep.jsonl`, `uptime.jsonl`, `box.<job>.txt`), `out/<arm>/batch/run.log`.

Results, rebuilt after every job: `/home/smarton/fasth3/private/flash/timings/ROWS-author.md`, `NOTE-1.txt`,
`NOTE-2.txt`, `NOTE-3.txt`, `MESSAGE.txt`. The chain posts each `ROWS flash timings author` note part once.

A chain restarts safely: run the same `ttp detach ... chain1473.sh <n> <arm> 10 5 15` line again; it adopts the
job in `<n>.state` and skips finished clip lengths.

## Next step

1. `bash tt-project/t1473/wait1473.sh 1` passes once the sparse 10 s cells are timed or a chain has ended.
   Then read `tail -c 1500 tt-project/t1473/s.results d.results` and `head -c 4000
   /home/smarton/fasth3/private/flash/timings/ROWS-author.md`. Check the rows (reconcile lines, misses, load,
   soft mode) and put `MESSAGE.txt`, corrected where the read shows it wrong, in result.json `message`.
2. A chain whose `.done` is not 0: read its last job's broker log (`tt-device-mcp logs <id> | tail -c 4000`; no `-j`),
   quote the last 20 lines and the first error line, fix what is ours and start the chain again.
3. While a chain still runs: hand off `waiting` with `retry_when` `bash tt-project/t1473/wait1473.sh 2`.
4. When both ended: the nine rows with the conclusion per cell, `ttp obligation receipt o569 "<rows path>"`,
   delete `/home/smarton/fasth3/data/t1473/dit_cache`, `jit`, `tmp` (keep `out/`), post `du -sh`, close ledger
   entry 8110 on blx04 if the folder is gone, hand off `done` with `no_push`.
5. Step 4 of the spec (only if task 1467 posted "ROWS lane beanfield broker"): the three 10 s cells once on
   yyz2-d35u08, named as that box's.

Limits: 600 s jobs, never 1200; device only through the broker; no other model timed; the port (task 1474) is
not touched; nobody outside is contacted.
