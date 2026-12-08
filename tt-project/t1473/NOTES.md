# Task 1473: HyperFlow Flash timings with the author's own branch and bench test

State at 20:38 PST 12-07 (run 5442). Read this first; do not redo finished steps.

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

Two chains, started again 20:22 PST 12-07 with `ttp detach` (logs `s1473c.log`, `d1473c.log` in run folder 5442):

- `s` = `chain1473.sh s sparse 10 5 15`: 10 s done (job 774); 5 s is blx04 job 782 (place 4 in line at 20:36 PST)
- `d` = `chain1473.sh d dense 10 5 15`: 10 s done (job 775); 5 s is blx04 job 783 (place 5)

Before every submit the chain now runs `preflight` on CPU (coordinator's update of 20:15 PST): `run1473.sh ... check`
(input paths), the env file parsed, the spec's command compared, and `run1473.sh ... collect` with
`T1473_COLLECT_ARCH=blackhole` through fasth3-cpu: exactly `<Function test_flash_bench[blackhole-4x8]>`, 1 selected.
A failed preflight submits nothing and ends the chain with 13.

History: jobs 763 and 764 (19:38 PST) waited 995 s, ran 5.5 s, exit 4 (`collected 0 items`: id `[NOTSET-4x8]`
exists only where no device is visible); fixed in commit f5bf248e8c35.

Files of a chain `<n>` in this folder (untracked on purpose): `<n>.state`, `<n>.log`, `<n>.results` (one line per
job, in PST), `<n>.ran-<seconds>` (job ids), `<n>.seg-<seconds>.done`, `<n>.done` (the chain's exit: 0 = all
cells timed; a restart moves it to `<n>.done.old`), `<n>.refused`, `soft-<arm>` (a timed run compiled programs
after the warm call, so later jobs record the misses and do not raise his assert: say so in the rows),
`note-<part>.posted`.

Data: `/home/smarton/fasth3/data/t1473/out/<arm>/bench/fl2va.jsonl` (his records), `out/<arm>/side/` (ours:
`events.jsonl`, `warm.jsonl`, `prep.jsonl`, `uptime.jsonl`, `box.<job>.txt`), `out/<arm>/batch/run.log`.

Results, rebuilt after every job: `/home/smarton/fasth3/private/flash/timings/ROWS-author.md`, `NOTE-1.txt`,
`NOTE-2.txt`, `NOTE-3.txt`, `MESSAGE.txt`. The chain posts each `ROWS flash timings author` note part once
(part 1, sparse 10 s, went out 20:21 PST; parts 2 and 3 go out when the sparse and the dense chain end).

A chain restarts safely: run the same `ttp detach <new name> --idle-ok "waits on the blx04 broker" -- bash
tt-project/t1473/chain1473.sh <n> <arm> 10 5 15` line again; it adopts the job in `<n>.state` and skips finished
clip lengths. Stop an old driver first by its process group (`kill -- -$(ps -o pgid= -p $(cat <n>.pid))`).

## Rows so far (blx04, 10 s cells; host load 55-76 on 32 cores, so told with their load, not used for the match)

Seconds per clip, median (min-max) of 3 timed calls after 1 warm call; 0 programs compiled in timed runs; firmware
bundle 19.16.0; the test prints no clock.
- sparse 0.9 (job 774, 20:14-20:21 PST, load 55-59): from text 13.59 (12.48-16.07) / his 10.44; first keyframe
  10.98 (10.79-11.08) / 11.40; first + last 12.83 (12.33-14.87) / 12.87. Per forward 1.24 / 1.31 / 1.41 s.
- dense (job 775, to 20:27 PST, load 75-76): 16.68 (16.41-18.68) / 13.54; 19.34 (17.31-20.00) / 14.20;
  19.81 (16.75-19.84) / 15.22. Per forward 2.04 / 2.12 / 2.19 s.
- The video decode holds the spread: 1.75-7.63 s per call with the host load (its device part is steady, the
  host-side joining of chunks is not). Denoise is steady inside a cell.
- Open reading (not shown yet): his sparse-to-dense gap is 2.35 s on the 10 s first + last clip, ours is 4.67 s
  in the denoise alone; his sparsity may not be 0.9, or his dense forward is faster than ours.

## Beanfield box yyz2-d35u08 (coordinator's updates of 20:15, 20:17 and 20:34 PST)

- The route from blx04 to the Beanfield boxes is down since about 20:19 PST. Do not wait for it: all cells run on
  blx04. If it returns and task 1467 posts `ROWS lane beanfield broker` (its job line), the three 10 s cells of both
  arms run there once more, named as that box's, never beside blx04 rows. `wait1473.sh 3` passes on that note
  until `bean.taken` exists in this folder (touch it once the cells there are queued, or once it is plain they
  cannot run).
- What these cells need on the box and is NOT there (tt-project/t1467/NOTES.md, tt-project/t1452/NOTES.md): main
  87a83b29395d's source with its built files (recipe: steps `src` and `bundle` of tt-project/t1452/setup1452.sh,
  bundle `/home/smarton/fasth3/data/t1452/stage/ship/bundle.tar.xz`, 47 MB; the box has sfpi inside its
  74d30a3909cd tree, sums in task 1452's stage `in/SHA256SUMS.sfpi`), the author's tree (git archive of
  4bf18ea1f153, as setup1452.sh does), `plug1473.py`, a box copy of `run1473.sh` as `tasks/t1473/<script>.sh`
  (started by `BOX1467=yyz2-d35u08 bash tt-project/t1467/start1467.sh own TAG 570 t1473/<script>.sh`, which gives
  T1467_T, T1467_JOB, T1467_JOBDIR, T1467_DEADLINE), the cases file and pictures (`$T/in/frames/ex4-*.png` are
  there), and the two transformer weight caches of his pipeline (`transformer_resident_adaln_flash_fl2va_bf16_914cbb9c38f9`
  and `..._vsa`, 76 G together on blx04: too large for the bridge, so they are written on the box by the first
  jobs through the plugin's resumable write; count several 570 s jobs per arm before a timed run).
  Text encoder, VAE and audio caches: link the lane's `$T/cache/dit/minimax-h3/<leaf>` if the leaf names match
  those in `/home/smarton/fasth3/data/t1473/dit_cache/minimax-h3`.
- Every change on that box goes in its ledger (`ttp machines change add yyz2-d35u08 ...`); ssh only under
  `ttp lock --shared yyz2-d35u08 --`, not in minutes ending 7, 8, 9; never edit tt-project/t1467 or t1452.

## Next step

1. `bash tt-project/t1473/wait1473.sh 3` passes once both chains ended, one ended with a failure, or the lane note
   shows. Then read `tail -c 1500 tt-project/t1473/s.results d.results` and `head -c 6000
   /home/smarton/fasth3/private/flash/timings/ROWS-author.md`. Check the rows (reconcile lines, misses, load,
   soft mode) and put `MESSAGE.txt`, corrected where the read shows it wrong, in result.json `message`.
2. A chain whose `.done` is not 0: read its last job's broker log (`tt-device-mcp logs <id> | tail -c 4000`; no `-j`),
   quote the last 20 lines and the first error line, fix what is ours and start the chain again.
3. While a chain still runs: hand off `waiting` with `retry_when` `bash tt-project/t1473/wait1473.sh 3`.
4. When both ended: the nine rows with the conclusion per cell (each told with its host load), `ttp obligation
   receipt o569 "<rows path>"`, delete `/home/smarton/fasth3/data/t1473/dit_cache`, `jit`, `tmp` (keep `out/`),
   post `du -sh`, close ledger entry 8110 on blx04 if the folder is gone, hand off `done` with `no_push`.
5. Commit every tracked file changed here with `tt-project/harness/bin/tp-commit` before each hand-off.

Limits: 600 s jobs, never 1200; device only through the broker; no other model timed; the port (task 1474) is
not touched; nobody outside is contacted.
