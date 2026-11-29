# t1007 notes (current from run 3628; the worktree sits on the `-land` branch, so the notes live here)

Task: Sol against dense on 15 s Mystic clips (0.25 fuse, stem v1tm025), per job kind and step count, both
orientations; where a kind holds, its bound in `SOL_DEFAULT_ON_REF` goes from 10 s to 15 s, one commit a kind, landed
on ltx-rt with `ttp push --detach` from the `-land` branch. Deadline for a landing: 20:08 PST 11-29.

## State at 03:27 PST 11-29

- 03:15 PST: ltx-rt moved to 1bdbeebd963 (#1003's commit: pipeline_minimax_h3.py and two test files, not policy.py).
  The landing commit was rebased onto it: head `85abbe68477` (same 5 lines; 313 host tests pass on it; `ttp checks
  --target origin/ltx-rt --detach` started 03:17 PST, result `ttp checks --result tt-project/state/runs/3628`).
  The lines below about `33aea7fe442` describe the same commit before the rebase: its review lane verdict and the
  default-path job 335 (tree snapshot tree-33aea7fe4424) were made on it. 1bdbeebd963 changes the Sol schedule's
  first step only for the 10 s v1.0 Turbo text cell (`SOL_COUNT_LOWRES_DEFAULTS`), so job 335 still shows the
  default path of a 15 s Mystic reference job.
  03:22 PST: `ttp checks` on 85abbe684772: 4 checks passed (added-tests rerun skipped as before).
  03:26 PST: review lane rerun on 85abbe68477 (base 1bdbeebd963): pass, no findings, `state/runs/3628/ponytail.json`.
  A later run copies that file to its own `$TTP_RUN_DIR` while HEAD is 85abbe68477 and origin/ltx-rt is still
  1bdbeebd963; if ltx-rt moved again: rebase, host tests, checks and a new lane run on the new head.

- Landing head: `33aea7fe442` on `ttp/t1007-sol-on-15-s-mystic-clips-rows-against-de-land` (one commit on
  origin/ltx-rt bc83f80b9d3): ("reference", 4) on EROS_MAX_V1_TURBO_MYSTIC_025 to get_num_frames(15), two test rows
  (`[v1tm025-env19-reference-4-362-True]` fails on the base).
  - host tests: test_sol_schedule_minimax_h3.py + test_policy_minimax_h3.py, 313 passed.
  - `ttp checks --target origin/ltx-rt`: 4 checks passed on 33aea7fe4424 (runs/3628/checks.rc = 0; its rerun of the
    added tests was skipped, the named host tests above cover them).
  - review lane: runs/3628/ponytail.json, verdict pass, head 33aea7fe4424..., no findings.
  - default-path device run: chain `chain1007d` (starter `god1007.sh 33aea7fe442 qdef4`, plan `qdef4.plan` =
    `default=mystic025-r2v5-15s-4-portrait/1`), blx04 job 335, queued 03:07 PST behind jobs 333 and 334. Result:
    `/home/smarton/fasth3/data/t1007/out025-33aea7fe4424/mystic025-r2v5-15s-4-portrait/` (results.jsonl: the row of
    arm `default` must show the Sol schedule with `sparse_forwards` 1). While it waits, `first.qdef4` makes
    `blx04-submit.sh` refuse the q chain's labels (at most 90 minutes; removed when the chain ends).
  - NOT pushed: the push waits for the landscape VBench rows (below) and the device run.
- Verdict, reference jobs at 4 steps (5 image references):
  - portrait `qr4p`: dense 21.53 s, Sol 20.38 s. VBench means dense -> Sol: subject 0.8596 -> 0.8615, background
    0.9146 -> 0.9060 (seed 0 -0.024, dense seed SD 0.034), imaging 0.6915 -> 0.6932. Background ratio_own 1.10, -, 1.00
    (seed 1: no textured static background). Audio level on 3 of 3 seeds. Frames: same to the eye.
  - landscape `qr4l`: dense 20.22 s, Sol 19.28 s. Background ratio_own 1.04, 0.98, 0.95. Audio level on 3 of 3.
    Frames: same to the eye. VBench: `post/vb/qr4l.*.fast.log` (6 rows; one done at 03:09, about 9 min a row on
    blx04 while exabox job 244042 waits in Slurm's queue). `post/qr4l.fast.done` appears when all steps ended.
  - side-by-side frames: `/home/smarton/fasth3/private/sol-mystic-15s-sheet/sbs/<label>.s<seed>.{frames,crop}.jpg`
    (`fasth3-cpu bash tt-project/t1007/sbs1007.sh <label> <cell>`).
- Rows left render in chain `chain1007q` (starter goq1007, run 3618): qr8p done; qr8l qt4p qt4l qi4p qi4l qt8p qt8l
  qi8p qi8l to go. Their verdict steps run by themselves in `fastq1007.sh` (detached in run 3628): per label
  `post/<label>.table.txt`, `.vb.txt`, `.bg.jsonl`, `audio/<label>/audio.txt`, `.fast.done`.
- Reference 8 steps, portrait `qr8p` (rendered 02:42 PST, verdict steps queued behind qr4l's): dense 37.82 s, Sol
  32.27 s (dense forward 4030 ms, sparse 2981 ms, 5 sparse forwards).
- Wake probes: `bash tt-project/t1007/wakeland1007.sh` (run 3628's wait: qr4l's verdict steps and the default-path
  job, or a failure on either side); `bash tt-project/t1007/wakeq1007.sh r4|r|all` for the rows alone.

## Next steps

1. When `post/qr4l.fast.done` is 0: read `post/qr4l.vb.txt`. Holds = the three fast dimensions within dense's seed
   spread, as on portrait. Check the device run's row. Then `ttp push --detach` (head must still sit on
   origin/ltx-rt's tip, else rebase and redo checks, review lane and nothing else: the tree's own lines are the same),
   `ttp note "landed: <sha> ..."`, `ttp note --reply 77fab95792b0a9ad "... [Authored by AI]"` to sulphur (reference
   workers at 4 steps can leave H3_SOL_ATTN unset up to 15 s from this sha), `bin/fasth3-gap-row`.
   If it does not hold: land nothing, numbers and sheet path to the coordinator and sulphur at once.
2. Reference 8 steps (qr8p, qr8l), then text and image kinds, the same way: one commit a kind on the tip, with its
   test row, checks, review lane and one default-path device run (`god1007.sh <sha> <label>` with a `default=` plan).
3. Folded from #1008 (o174), not started: limit `MINIMAX_H3_STEP_CACHE_IMAGE_DEFAULTS` to start-frame jobs with a
   test (or render 5 pan/tracking pairs for last-frame-only and first+last jobs), and check that the warm-up
   (`_step_cache_default`, pipeline_minimax_h3.py:3823) reads the image table too. Own commit, after the first landing.

## Host tests on an ltx-rt tree

    B=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t889 && source /home/smarton/fasth3/tt-metal/python_env/bin/activate && export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONPATH=$PWD:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 && python -m pytest --rootdir=. --confcutdir=. -q -p no:cacheprovider <test ids>
