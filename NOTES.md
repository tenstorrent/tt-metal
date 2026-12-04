# Task #1290: a transformer swapped into the H3 pipeline is served (notes, not for ltx-rt)

Order: user message id 3004 (19:04 PST 12-03) and 3006; coordinator updates 20:03 and 20:15 PST 12-03.
Obligation o488: milestone `fix-landed` due 23:45 PST 12-03 (receipt after the landing).

## State at 20:50 PST 12-03
- S1 done: culprit tt-metal main c947577e109c (PR 66950, the residency manager), on ltx-rt since merge 47da4f5379dd.
- S2 done: blx04 job 570 on 68ead95632ea, serving's own `hotswap.h3_dit_swap` (ltx-server 9c22d25fa, read-only
  git-archive copy in /home/smarton/fasth3/data/t1290/ltx-server-9c22d25fa): KeyError at residency.py:82.
- S3: code head e807d9636dd3 (one commit: the `_transformer` property and the test file, 173 added lines). The branch
  `ttp/t1290-fix-a-transformer-swapped-into-the-h3-pi-land` points at it (ltx-rt tip 68ead95632ea + this commit).
  Host tests: new test 2 passed on the head, 2 failed (KeyError) on the base. Review (ponytail, opus): Ship, no block;
  verdict file in the run folder. `ttp slop`: nothing. `ttp checks --target origin/ltx-rt`: started 20:47 PST.
- S4 jobs (4 allowed, 570 was the first; none left after these):
  - 575 `rt`: the tree's own device test, chain `chain1290-rt` -> /home/smarton/fasth3/data/t1290/out/rt/
  - 576 `s4a`: start ErosMax, serving's switch call both ways + idle-warm-shaped calls, chain `chain1290-s4a`
  - `s4b`: start Mystic; `after-rt1290.sh` submits it only when `out/rt/done` exists (chain `chain1290-s4b`).
    Exit 3 of that script: the tree's test did not pass, nothing submitted, one job left for the fixed head.

## Next step
1. Read `tt-project/t1290/chain1290-{rt,s4a,s4b}.results`, `out/<label>/{renders,switches}.jsonl`, `run.last.log`.
   Expected crc32: v1t clips e771c80c, v1tm025 clips 442beac0 (task 1253's fresh loads on 68ead95632ea);
   `old_in_table` and `old_in_evicts` false; `transformer_loads` grows only at the fresh load.
2. Rows: `fasth3-cpu python_env/bin/python tt-project/t1290/rows1290.py <label>/<clip> <label>/<clip> ...`.
3. Land: `git switch ttp/t1290-fix-a-transformer-swapped-into-the-h3-pi-land` (must still be origin/ltx-rt + 1),
   `ttp push --detach`, then `ttp note "landed: ..."`, `ttp obligation receipt o488 ... --milestone fix-landed`,
   the note to sulphur, `ttp push --own --detach` for the task branch, remove the large .yuv files.
