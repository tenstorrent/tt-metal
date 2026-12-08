# Task 1486: HyperFlow Flash timings, the 10 s cells of both arms on a quiet box

no_push: timing rows and notes only; nothing of this task goes to ltx-rt.
Order o569 (message id 3970: 'did you match parshwa's timings on flash yet?'). Obligation o569: progress every 2 h,
receipt once the rows note exists.

## State (run 5498, 2026-12-07 23:10 PST)

- No device job ran and no file outside this folder changed in this run.
- The coordinator's update of 23:05 PST 12-07 replaces the spec's plan:
  - no rerun of the 10 s cells on blx04 (measured in runs 5466 and 5493: the denoise stage moved by at most 0.11 s
    under load, the decode by 1.75 to 7.6 s);
  - task 1473's data folder `/home/smarton/fasth3/data/t1473` (80G, blx04 ledger entry 8110, ends 2026-12-09 19:19 PST)
    stays until the quiet-box cells are done: they need its caches and weights. If the wait runs past 12-09, move the
    entry's end before it lapses.
  - the quiet box is yyz2-d35u08.
- The task waits on `wait1486.sh` (model-free, read-only): exit 0 once
  1. the loopback forward to yyz2-d35u08 listens on blx04 (127.0.0.1:2253, from `ssh -G yyz2-d35u08`; the user's Mac
     opens it; down since about 20:15 PST 12-07, known outage until 09:00 PST 12-08), and
  2. task 1467's note `ROWS lane beanfield broker` is in a run's progress file (task 1467 was still queued at 23:07 PST).
  At 23:10 PST neither held.

## Rules for yyz2-d35u08 (from the update)

Device jobs only through tt-buddy's broker, one at a time, at most 570 s. No reset, no power cycle, no change to power,
clock or hugepage settings. Files only under /mnt/raid/smarton. No token or key on the box. Quad told before the first
job and at the end. Re-read tt-buddy's free-box file and Quad's box-status file before each job. Create no tunnel, key
or login. The staging and the job line belong to task 1467: start no job before its lane note exists, and take the job
line from that note (the line in t1473/NOTES.md, `BOX1467=yyz2-d35u08 bash tt-project/t1467/start1467.sh own TAG 570
t1473/<script>.sh`, may have changed). ssh only under `ttp lock --shared yyz2-d35u08 --`, not in minutes ending 7, 8, 9.
Every change on the box goes in its ledger (`ttp machines change add yyz2-d35u08 ...`). Never edit tt-project/t1467 or
tt-project/t1452.

## Next step, once wait1486.sh passes

1. Read task 1467's lane note and its NOTES.md for the job line and what is already staged on the box.
2. Stage what the author's arm lacks there: the list in `tt-project/t1473/NOTES.md` lines 94-116 (main 87a83b29395d's
   source and built files, the author's tree as a git archive of 4bf18ea1f153, `plug1473.py`, a box copy of
   `run1473.sh`, the cases file `/home/smarton/fasth3/private/flash/timings/cases-standin-1473.json` and pictures, and
   his two transformer weight caches, written on the box by the first jobs: several 570 s jobs before a timed run).
   The port arm: our port as served, as task 1474 timed it on blx04 (`tt-project/t1474/chain1474.sh`,
   `SETTINGS-port-1474.txt` in the timings folder) and as task 1467 runs Flash on that box (`flash1467.sh`,
   `drive_flash1467.py`).
3. Both arms in the same hour: his branch 4bf18ea1f153 with his bench test as committed (dense) and our port as
   served; the three 10 s cells (from text, first keyframe, first + last); 3 timed calls after 1 warm call.
4. Per cell the stage split: forwards, decode, text, picture, audio, set-up, rest.
   reconcile: per-step x steps + stages = whole clip, residue named.
   gap: clip time against the author's table (dense 13.54 / 14.20 / 15.22 s) and against 8.0 s for the 10 s
   first + last clip; each open cut with seconds per clip, measured or estimated; the gap left.
   Rows are named as that box's and never set beside blx04 rows.
5. One note `ROWS flash timings quiet-box` (at most 2 parts, each under 1,100 characters);
   `ttp obligation receipt o569 "<evidence>"`.
6. Look at `/home/smarton/fasth3/data/t1473`, then `rm -rf /home/smarton/fasth3/data/t1473`,
   `ttp machines change close 8110`, post the size freed.

cells: quiet-10s-author, quiet-10s-port, stage-split, cleanup

## Earlier rows on blx04 (for reading only, never beside the quiet-box rows)

10 s cells, ours with his branch / his table: dense (load 75-76) 16.68 / 13.54, 19.34 / 14.20, 19.81 / 15.22;
with the decode at its lowest seen 14.89 / 15.67 / 16.18 s. Our port, dense, task 1474: 14.47 / 14.99 / 16.81 s.
Files: `/home/smarton/fasth3/private/flash/timings/` (ROWS-author.md, CONCLUSION-author.md, MESSAGE-final.txt).
