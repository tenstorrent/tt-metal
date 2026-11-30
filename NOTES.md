# t1039: LCM sampler (order msg 1829, obligation o302, due 2026-11-30 10:00 PST)

Times in PST. Branch `ttp/t1039-lcm-sampler-for-10eros-max-v1-turbo-and-`. Result folder
`/home/smarton/fasth3/private/lcm-sampler/` (LCM.txt holds the tables, index.html the pairs), raw data
`/home/smarton/fasth3/data/t1039/`.

## State at 05:15 PST 11-30 (run folder `tt-project/state/runs/3783`): finished
- comfy-check: **yes**. Rule written first: `tt-project/t1039/RULES.txt` (never rewrite it).
- All four cells **keep Euler** (floor25 miss): v1t-8f 0.490/0.441, 7 of 12; v1t-6f 0.324/0.322, 2 of 4; mystic-8f
  0.434/0.460, 2 of 4; mystic-6f 0.395/0.359, 3 of 4 (gain 0.036 against 0.108). LCM.txt lines 1-7 are final.
- **Landed on ltx-rt 04:55 PST: `0447200545762321ce1fbd139bd5cc2b919c175c`**, the sampler as an opt-in switch only
  (`MINIMAX_H3_SAMPLER=euler|lcm`, Euler in every cell, no default changed; updates 03:32 and 04:06 PST).
  - Switch check on that commit: blx04 job 607, pass (unset = the measured Euler clip frame for frame, `=lcm` = the
    measured LCM clip frame for frame; `lcm-sampler/switch_044720054576.json`, `tt-project/t1039/chain1039s.results`).
  - Checks 4 of 4, lean lane pass (`runs/3783/ponytail.json`), review #1043 pass.
  - `landed:` note sent; note to sulphur `2da956f29c8ba4b1` (delivered). The land worktree is removed.
  - Limit from review #1043, sent 05:13 PST as an addendum to the `landed:` note and to sulphur
    (`2fc0fb1becbb0f0d`): with `=lcm` the output is valid only for files without PDD heads and without step
    endpoints (v1 Turbo and Mystic 0.25 qualify); a file with PDD heads is not refused yet and would render wrong
    with no error. The refusal is the review's follow-up, not this task's.
- Held, never pushed: the 8-forward default for the v1t file, `2c43806c270c` on local branch
  `ttp/t1039-held-v1t-8f-default` (patch `tt-project/t1039/commit2-v1t-8f-default.patch`; job 594 evidence in
  `chain1039d.results`). It lands only on the user's word: rebase onto the landed switch commit, a fresh default-path
  run, the lean lane.
- Shimmer facts (update 04:06 PST (f), message id 1848): `lcm-sampler/P90.txt` (+ `shimmer.jsonl`, `shimser.jsonl`,
  `luma.jsonl`), in LCM.txt and on the page; result notes 04:41 PST (v1t) and 04:52 PST (Mystic). Still-camera cases,
  so facts, not a verdict; the slow-camera renders are another task's.
- VBench: not run (update 04:35 PST: no default changes); `judge1039.py` has `VBENCH_NOT_RUN` for the C2 line.
  Scoring ended on the coordinator's decision (update of 04:55 PST, read 05:08 PST): `ttp detach --stop table1039` at
  05:09 PST ended the table chain and its four `fasth3-score --list` drivers (all processes gone; blx04's four scoring
  places free at 05:13 PST). Exabox at 05:10 PST, over the shared connection, own job ids only: cancelled 244917
  (running, bh-glx-110-a08u14), 245026 (running, bh-glx-110-a02u14), 244937, 244956, 244957 (waiting); 244871, 244873,
  244874, 244972, 244973 had ended. Nothing of this task is left in Slurm (checked 05:13 PST). The partial scoring logs
  are `tt-project/t1039/table1039.log.vb-*`; `table1039.sh`'s last `result:` note was never sent.
- Hand-off check (first result.json sent back): the five new tests run on the base commit `14ba7cfd9dda` with the
  landed test files: 5 failed (no `SAMPLER_LCM_DEFAULT`, `lcm_step`, `lcm_noise_generator`), 4 passed (the four cases
  of `test_sigmas_are_comfy_simple_schedule`, which pins the schedule the base already has); on the landed code 9
  passed. Logs `runs/3783/out/clip-1.log` and `clip-2.log`. `runs/3783/mkresult.py` writes result.json.
- CPU steps: `nice -n 19`, at most 4 threads (update of 04:55 PST).
- Nothing changed here for user order o278 (user msg #1862): the slow-camera table is two new tasks' work; they use
  the switch from origin/ltx-rt.

## Code
- On ltx-rt: `044720054576` (the three branch commits `8c6b0079adf1`, `fd5c6682578`, `92511d28a96` squashed; same tree
  under models/). Host suite: 270 passed, 1 skipped. The endpoints refusal has no test of its own.
- Review #1043's follow-up (not done here; a fresh branch from ltx-rt): refuse weights with PDD heads, test both
  refusals, raise before the step cache is allocated.
