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

State at 21:46 PST 12-07 (run 5466). The broker power-cycled blx04 at 21:36 PST (one chip off the fabric); the box
is back since 21:38 PST. Everything detached before that is gone. What the result files show (read live, not from
old markers): 10 s and 5 s cells of both arms are timed (jobs 774, 782 sparse; 775, 783 dense); only the 15 s
cells of both arms are left. Their submits were refused 36-40 times before the reboot (sulphur's hold, below).

Two chains, started again 21:42 PST 12-07 with `ttp detach` (logs `s1473e.log`, `d1473e.log` in run folder 5466):

- `s` = `chain1473.sh s sparse 10 5 15`: 10 s and 5 s skipped as done; 15 s preflight ok, submit refused
- `d` = `chain1473.sh d dense 10 5 15`: the same

The refusal: "users first: sulphur holds the box" (`/home/smarton/sulphur/ltx-server/tt-project/state/holds/
blx04.test-hold`, sulphur task 9560, set 20:37 PST 12-07, expires 02:37 PST 12-08 at the latest). The chains retry
every 60 s, up to 1000 tries (about 16 h), and submit by themselves once the hold lifts. Nothing to do but wait.

False end markers (fixed in commit c148015db051): the reboot killed the old drivers and their EXIT trap wrote
`s.done` = `d.done` = 0 with the 15 s cells not run. A killed driver now writes no marker, and `wait1473.sh 3`
(commit 1944a145afc8) passes when a driver is gone without one. Run 5466 removed the two false markers.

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

## Rows so far (blx04, 10 s and 5 s cells of both arms; host load 36-76 on 32 cores, told with each row)

Seconds per clip, median (min-max) of 3 timed calls after 1 warm call; 0 programs compiled in timed runs; firmware
bundle 19.16.0; the test prints no clock. Ours / his (ratio); per forward; video decode.
- sparse 0.9, 10 s (job 774, to 20:21 PST, load 55-59): from text 13.59 (12.48-16.07) / 10.44 (x1.30), 1.24, decode
  5.18; first keyframe 10.98 (10.79-11.08) / 11.40 (x0.96), 1.31, 1.80; first + last 12.83 (12.33-14.87) / 12.87
  (x1.00), 1.41, 3.02.
- sparse 0.9, 5 s (job 782, to 20:49 PST): 7.67 (7.46-7.81) / 4.54 (x1.69), 0.61, 3.08; 7.05 (6.93-7.29) / 5.58
  (x1.26), 0.64, 1.95; 9.12 (6.99-9.13) / 6.27 (x1.45), 0.74, 3.40.
- dense, 10 s (job 775, to 20:27 PST, load 75-76): 16.68 (16.41-18.68) / 13.54 (x1.23), 2.04, 3.54; 19.34
  (17.31-20.00) / 14.20 (x1.36), 2.12, 5.47; 19.81 (16.75-19.84) / 15.22 (x1.30), 2.19, 5.36.
- dense, 5 s (job 783, to 20:53 PST): 6.33 (5.96-8.74) / 5.80 (x1.09), 0.71, 1.13; 7.35 (7.32-7.41) / 7.06 (x1.04),
  0.89, 0.92; 7.77 (7.68-8.04) / 8.09 (x0.96), 0.94, 0.88.
- Reading (run 5466): 5 of 12 cells are within 10% of his (dense 5 s all three, sparse 10 s both keyframe cells).
  Where we are slower, the video decode holds most of it: 0.88-5.47 s per call with host load (its device part is
  steady, the host-side joining of chunks is not); with a 0.9-1.1 s decode most cells would be at his number.
- Two cells cannot be explained by the decode: sparse from text 5 s (our denoise 3.96 + text 0.16 + best decode
  about 1.0 + audio 0.43 = about 5.5 s against his 4.54) and the dense 10 s cells (our denoise 12.5-13.4 s is
  1.0-1.5 s more than his whole-clip number leaves room for; measured at load 75, and untraced forwards slow down
  with host load). So his sparse setting may not be 0.9, or his box was quiet. A repeat of the 10 s cells on a
  quiet host would settle the decode part; it is not ordered and not started.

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

## Final state (run 5493, 2026-12-07 23:00 PST): done

- All 18 cells are measured on blx04, n=3 timed calls each after 1 warm call, 0 program-cache misses: sparse
  jobs 774 (10 s), 782 (5 s), 987 (15 s); dense jobs 775 (10 s), 783 (5 s), 986 + 991 (15 s; job 986's exit 7
  was the script's own resumable exit, job 991 finished it). Both chains ended with fail=0. Nothing was lost in
  the reboot of 21:31 PST and nothing was resubmitted by hand.
- Verdict per cell: `/home/smarton/fasth3/private/flash/timings/CONCLUSION-author.md`, written with `cells.json`
  by `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I
  tt-project/t1473/conclude1473.py` from the bench records and `ROWS-author.md` (which `rows1473.py` writes:
  never edit either by hand). The chat answer is `MESSAGE-final.txt` there (in result.json `message`).
- Read: dense (his test as committed) 5 s reproduces (x0.96-1.09); dense 10 s is +3.1 to +5.1 s at host load 75,
  of it 1.8-3.7 s video decode under load and 1.0-1.5 s outside the decode; dense 15 s is +2.6 to +3.2 s,
  2.1-2.6 s of it outside the decode. Sparse at an assumed 0.9: 5 s +1.5 to +3.1 s (mostly decode), 10 s keyframe
  cells match, 15 s ours 0.2-3.8 s faster; his sparse/dense ratios differ from ours, so his setting was most
  likely not ours. "At decode floor" means the lowest decode of any timed run at that length in either arm
  (5 s 0.82 s, 10 s 1.75 s, 15 s 2.14 s) put in place of the cell's own decode.
- Disk: `/home/smarton/fasth3/data/t1473` is 80G by `du -xsh` (dit_cache 76G, mostly reflink copies; jit 4.5G;
  out 34M). No dumps were written; the empty `tmp` is removed. The caches are KEPT under blx04 ledger entry 8110
  (ends 2026-12-09 19:19 PST) so a repeat on blx04 costs one job per arm and length. The bench records are copied
  to `/home/smarton/fasth3/private/flash/timings/records-t1473`. o569 has its receipt.
- Not run: the 10 s cells on yyz2-d35u08. Task 1467 has not posted `ROWS lane beanfield broker` (checked 22:57 PST).

## Next step (for a follow-up, not this task)

1. Once the lane note shows: the three 10 s cells of both arms on yyz2-d35u08 with the set-up list above, rows named
   as that box's and kept apart from the blx04 rows. Or, on blx04 when its load is low: `chain1473.sh` again for
   length 10 (the caches are there), then `rows1473.py` and `conclude1473.py`.
2. At the end: `rm -rf /home/smarton/fasth3/data/t1473` and `ttp machines change close 8110`.

Limits: 600 s jobs, never 1200; device only through the broker; no other model timed; the port (task 1474) is
not touched; nobody outside is contacted.
