# t1367: old Eros at 4 forwards, step grids g16 (0 8 16 31 32) and g24 (0 8 24 31 32) against the kept served clips

Follows task 1357 (grid g31 = 0 12 24 31 32 missed rule lines a2 and g). Orders o496 and o497. No tree change
(`no_push`): renders, rows and a hand-off only. The rule is `/home/smarton/fasth3/private/blur-olderos/RULE-GRID10.txt`
(sha256 15dde2678ad1f2bc..., read only, no new line).

## End condition (coordinator, 13:25 PST 12-05)

As soon as both arms' rows exist: if neither grid holds lines a2 and g on the 10 seeds, render nothing further and hand
off the rows with one paragraph worded as a proposal to rest the step-grid search. Start no third grid.

## Layout

- Drivers: this folder. `drive_t1367.py` (arms g16, g24 added to task 1357's driver; node lists in `MAIN`),
  `run1367.sh` (one job: one model load, a resumable plan), `chain1367.sh` (one chain an arm, `chain_job`, at most 2
  jobs a chain, 4 for the task), `both1367.sh` (g16's chain, then g24's: one job of ours in line at a time),
  `post1367.sh loop` (exports, rows, scoring lists, tables, the early and `FIRST:` notes), `note1367.py`,
  `measure1367.py` / `chest1367.py` / `motion1367.py` (the arm comes from `T1367_ARM`), `wait1367.sh` (the wait probe).
- Job data: `/home/smarton/fasth3/data/t1367` (tree f08d45a1ebf1, cache and kernel cache as reflink copies of task
  1357's; clips under `out/q7a`).
- Results: `/home/smarton/fasth3/private/blur-olderos/grid10b/` (`TABLE-<arm>.txt`, `verdict-<arm>.json`,
  `CHEST-<arm>.txt`, `MOTION-<arm>.txt`, `rows/`, `clips/`, `pairs/`, `crops/`, `vb/`, `bg/`, `log/`). Served's parts
  (exports, rows, fur texts, VBench logs) are copies from task 1357's `grid10`; no served clip is rendered again.
- Served's records for the noise check: `/home/smarton/fasth3/data/t1357/out/q7a`.

## State

See the dated lines below; the newest is last.
- 14:08 PST 12-05 (run 4933): drivers written and syntax-checked; prep (`prep1367.sh`: tree, caches and pictures as reflink
  copies of task 1357's) running; ledger entries #7447 (data/t1367) and #7448 (grid10b), both end 2026-12-12 09:01 PST.
  Next: `run1367.sh q7a check <plan> -`, then launch from the run folder
  `ttp detach both1367 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1367/both1367.sh` and
  `ttp detach post1367 --idle-ok "waits on the blx04 job and on scoring" -- bash tt-project/t1367/post1367.sh loop`;
  the wait probe is `bash tt-project/t1367/wait1367.sh`. Nothing has run on the device yet.
