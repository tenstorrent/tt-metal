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

## Final state at 22:45 PST 12-03: landed, nothing left to do
- Landed: origin/ltx-rt = d929be7e91de8c63211a30febe69b09f0a4504ab since 22:01 PST 12-03 (`ttp push` by `land1290.sh`
  after job 583's gate was met at 21:59 PST; `tt-project/t1290/landed.sha`). Landed note, o488 receipts `repro-blx04`
  and `fix-landed`, and note 9003f22dacc959cc to sulphur (delivered and read) are filed.
- Job 583 (`fin`, on a tree copy of d929be7e91de), read by the worker of run 4704, not only by its exit code:
  the tree's device test passed (`out/fin/repotest.last.log`: 1 passed); with serving's `hotswap.h3_dit_swap`
  Mystic -> ErosMax -> Mystic both switches left the old transformer in no residency entry
  (`out/fin/switches.jsonl`); clips after a switch are bit-identical to a fresh load's, both ways
  (`tt-project/t1290/rows-fin.txt`: PSNR inf, PCC 1.0, max diff 0; the two models differ, 28.07 dB); the
  start-picture, first+last and text calls after a switch rendered. Contact sheets of six clips in `out/look/`.
- Device jobs used: 4 of 4 (570, 575, 576, 583), about 13.3 of 40 box-minutes.
- Push check: `tt-project/harness/checks/h3-host-tests.sh` now runs the fix's test file (harness repo commit
  14299315, with the stand-in plugin `fasth3_h3_device_stubs.py`): 668 passed, 2 skipped on this head (666 and 1
  before). Until then no push check collected the two host tests (`ttp checks` of run 4697: added tests skipped).
- Data kept under /home/smarton/fasth3/data/t1290 (3.1 G): `out/` (records, .yuv clips and sheets, kept as the
  evidence of the head run), `frames`, `dit_cache`, `cases.json`, the read-only ltx-server-9c22d25fa copy and
  `tree-d929be7e91de`. Removed: `jit`, `tmp` and the trees of 68ead95632ea and e807d9636dd3.

## Next step (history: how the landing was run)
The landing is model-free: `tt-project/t1290/land1290.sh` (detached as `land1290`, log and rc in the run folder of
run 4697, `tt-project/state/runs/4697/land1290.{log,rc}`) waits for chain1290-fin, reads the gate from job 583's
records (`land1290.sh gate` prints the verdict) and, only when it is met and origin/ltx-rt is still 68ead95632ea,
pushes d929be7e91de with `ttp push`, writes the landed note, o488's fix-landed receipt, the note to sulphur,
`tt-project/t1290/rows-fin.txt` (PSNR/PCC rows) and publishes this branch. `tt-project/t1290/landed.sha` holds the
landed commit. Its exit codes are in its header; anything but 0 leaves the landing to a model run.
1. Read `land1290.log`. Exit 0: check `landed.sha` against origin/ltx-rt, read `rows-fin.txt`, write the hand-off
   (the SW- lines), file o488's final receipt, remove the large .yuv files under /home/smarton/fasth3/data/t1290/out.
2. Exit 3 (gate not met): quote job 583's last 20 log lines and first error line; there is no job left (cap 4).
3. Exit 7 (ltx-rt moved): a rebased head had no blx04 run; the user's rule forbids the push without one.
4. The worktree is on the -land branch from the push until the script switches back; switch back before any commit.
