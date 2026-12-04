# Task #1290: a transformer swapped into the H3 pipeline is served (notes, not for ltx-rt)

Order: user message id 3004 (19:04 PST 12-03) and 3006; coordinator updates 20:03 and 20:15 PST 12-03.
Obligation o488: milestone `fix-landed` due 23:45 PST 12-03 (receipt after the landing).

## State at 21:35 PST 12-03
- S1 done: culprit tt-metal main c947577e109c (PR 66950, the residency manager), on ltx-rt since merge 47da4f5379dd.
- S2 done: blx04 job 570 on 68ead95632ea, serving's own `hotswap.h3_dit_swap` (ltx-server 9c22d25fa, read-only
  git-archive copy in /home/smarton/fasth3/data/t1290/ltx-server-9c22d25fa): KeyError at residency.py:82.
- S3: land head d929be7e91de8c63211a30febe69b09f0a4504ab = branch
  `ttp/t1290-fix-a-transformer-swapped-into-the-h3-pi-land` (ltx-rt tip 68ead95632ea + one commit: the `_transformer`
  property, 16 lines, and the test file, 157 lines). It is e807d9636dd3 with the device test's frame compare
  corrected (task-branch commit 6512d9915752): the pipeline file is byte-identical to e807d9636dd3's.
  Host tests on d929be7e91de: 2 passed; the same tests on 68ead95632ea: 2 failed (KeyError). Review (ponytail lane,
  opus, on d929be7e91de): pass, no findings. `ttp slop`: nothing. `ttp checks` on d929be7e91de: started 21:26 PST
  (`ttp checks --result tt-project/state/runs/4697`).
- S4 jobs (4 allowed: 570, 575, 576, 583; none left):
  - 575 `rt` (e807d9636dd3, the tree's device test): failed in the test's own code after the first render
    (`output.video.clone()` on the planar yuv420 numpy frames); fixed in 6512d9915752.
  - 576 `s4a` (e807d9636dd3, start ErosMax, serving's `hotswap.h3_dit_swap`): passed. v1t-fresh-1 e771c80c,
    v1tm025-swapped-1 442beac0, v1t-back-1 e771c80c, back-fl f01ced47, back-text 08f3aa62, back-2 e771c80c;
    `old_in_table`/`old_in_evicts` false on both switches; one fresh transformer load only.
  - 583 `fin` (d929be7e91de, plan `v1tm025,both`, chain `chain1290-fin`, submitted 21:11 PST, place 5): the tree's
    own device test first (log `out/fin/repotest.last.log`, pass marker `out/fin/repotest.done`), then the driver
    from Mystic with serving's call (`out/fin/{renders,switches}.jsonl`, `run.last.log`, marker `done`).
    Job exit 0 only when both passed; 6 = the tree's test or the driver failed; 7 = the clock or a signal.

## Next step
1. `cat tt-project/t1290/chain1290-fin.results`; read `out/fin/` as above. Expected crc32: v1tm025-fresh-1 and
   v1tm025-back-1 442beac0, v1t-swapped-1 e771c80c; `old_in_table` and `old_in_evicts` false.
   A failed job: quote its last 20 log lines and first error line; there is no job left (cap 4).
2. Rows: `fasth3-cpu python_env/bin/python tt-project/t1290/rows1290.py <label>/<clip> <label>/<clip> ...`.
3. Land only after job 583 passed: `git switch ttp/t1290-fix-a-transformer-swapped-into-the-h3-pi-land` (must still
   be origin/ltx-rt + 1), `ttp push --detach`, then `ttp note "landed: ..."`,
   `ttp obligation receipt o488 ... --milestone fix-landed`, the note to sulphur, `ttp push --own --detach` for the
   task branch, remove the large .yuv files under /home/smarton/fasth3/data/t1290/out.
