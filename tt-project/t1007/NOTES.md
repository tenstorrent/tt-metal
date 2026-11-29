# t1007 notes (current from run 3635; the worktree sits on the `-land` branch, so the notes live here)

Task: Sol against dense on 15 s Mystic clips (0.25 fuse, stem v1tm025), per job kind and step count, both
orientations; where a kind holds, its bound in `SOL_DEFAULT_ON_REF` goes from 10 s to 15 s, one commit a kind, landed
on ltx-rt with `ttp push --detach` from the `-land` branch. Deadline for a landing: 20:08 PST 11-29.

## State at 04:15 PST 11-29 (run 3635)

Two landings run by themselves, both detached in run 3635 (`state/runs/3635/<name>.{log,rc}`):

1. `land1007` (land1007.sh): lands the reference/4 commit `85abbe68477` (one commit on ltx-rt 1bdbeebd963) once chain
   `chain1007e` (god1007.sh 85abbe684772 qdef4 e; blx04 job of label qdef4, default path, H3_SOL_ATTN unset) ended 0
   and its clip in `data/t1007/out025-85abbe684772/mystic025-r2v5-15s-4-portrait/results.jsonl` shows the Sol
   schedule (362 frames, 3 dense steps, 1 sparse forward). Then it posts the `landed:` note, the reply to sulphur
   (77fab95792b0a9ad) and the o93 and o225 records, and writes `t1007/land1007.sha` and `land1007.posted`.
   Exit 3: clip missing or dense (nothing pushed). 6: ltx-rt changed the H3 pipeline folder or the two test files
   (nothing pushed: rebase, host tests, `ttp checks --target origin/ltx-rt`, review lane, then the push). 4: push
   ended without landing. The reason is in `t1007/land1007.fail`.
   Chain e submitted blx04 job 343 at 04:10 PST (refused before that by the queue rule: two FastH3 jobs waited).
   Job 335 (the first try, chain d) died in 0.3 s: `no tree snapshot of 33aea7fe442` (god1007.sh passed 11
   characters of the sha; fixed, it passes 12 now).
   Checks of 85abbe68477: 313 host tests, `ttp checks` 03:22 PST (run 3628), review lane pass 03:26 PST
   (`state/runs/3635/ponytail.json`, copied from run 3628).
2. `landsc1007` (landsc1007.sh): after land1007 ended 0 it lands the item folded in from task 1008 (o174), commit
   `0e37c03133a` on side branch `ttp/t1007-stepcache-prep` (worktree `worktrees/t1007-sc`, parent 85abbe68477):
   the Non-Turbo 6 s image step-cache default covers start-frame jobs only (`step_cache_default(...,
   keyframe_anchors=)`; a job with a last frame gets none), and the pipeline's warm-up reads the image table too.
   It picks the commit onto ltx-rt's tip in the task worktree, runs the host tests and `ttp checks`, pushes, posts
   the `landed:` note, a note to sulphur and o174's record, and writes `t1007/landsc1007.sha`.
   Exit 3: land1007 did not land. 5: host tests or checks failed. 6: ltx-rt changed policy.py,
   pipeline_minimax_h3.py or test_policy_minimax_h3.py since 85abbe68477 (pick by hand, review again). 4: push
   ended without landing. Reason in `t1007/landsc1007.fail`.
   Review lane (opus, fresh context): `state/runs/3635/ponytail-sc.json`, pass on 78e80cf2c1f; its one minor
   finding (a docstring sentence) is fixed in the amended commit 0e37c03133a, nothing else differs.
   Host tests on it: test_policy + test_sol_schedule + test_decode_order, 319 passed; the changed test fails on the
   sources before the commit. The commit needed `SKIP=check-models-do-not-import-tests` (the hook fails on
   models/tt_dit/tools/diffvae_bench.py:756, an LTX file already on ltx-rt, as in t932, t979 and t997).
   No device run: a last-frame job takes the every-step path it took before cc5324750d4.

Verdicts so far (5 image references, 3 seeds, dense -> Sol):
- reference, 4 steps, portrait `qr4p`: 21.53 -> 20.38 s. VBench means subject 0.8596 -> 0.8615, background
  0.9146 -> 0.9060, imaging 0.6915 -> 0.6932. Background ratio 1.10, -, 1.00 (seed 1: no textured static
  background). Audio level 3 of 3. Frames the same. Holds.
- reference, 4 steps, landscape `qr4l`: 20.22 -> 19.28 s. VBench means subject 0.9278 -> 0.9272, background
  0.9306 -> 0.9306, imaging 0.7387 -> 0.7402. Background ratio 1.04, 0.98, 0.95. Audio level 3 of 3. Holds.
- reference, 8 steps, portrait `qr8p`: 37.82 -> 32.27 s (forwards 32.26 -> 26.97 s; dense forward 4030 ms, sparse
  2981 ms, 5 sparse forwards). VBench means subject 0.8627 -> 0.8625, background 0.9063 -> 0.9090, imaging
  0.6976 -> 0.6978. Background ratio 1.11, -, 0.90. Audio -21.9 -> -21.9 LUFS, level 3 of 3. Frames the same
  (`sbs/qr8p.s{0,1,2}.frames.jpg`, `qr8p.s{0,2}.crop.jpg`). Holds. Landscape `qr8l` not rendered yet: no commit yet.
- Files per label: `/home/smarton/fasth3/data/t1007/post/<label>.{table.txt,vb.txt,bg.jsonl,fast.done}`,
  `post/audio/<label>/audio.txt`; sheets `/home/smarton/fasth3/private/sol-mystic-15s-sheet/sbs/` (made with
  `fasth3-cpu bash tt-project/t1007/sbs1007.sh <label> <cell>`).

Rows left render in chain `chain1007q` (starter goq1007, run 3618; held while `t1007/first.qdef4` exists, that is
until chain e ends): qr8l qt4p qt4l qi4p qi4l qt8p qt8l qi8p qi8l. Their verdict steps run by themselves in
`fastq1007.sh` (detached in run 3628).

Wake probe of run 3635: `bash tt-project/t1007/wakeb1007.sh <run 3635's folder> [epoch]` (0: a landing job ended
badly, or both landed and `wakeq1007.sh r` passes, or the epoch passed).

## Next steps

1. Read `t1007/land1007.{sha,posted,fail}`, `t1007/landsc1007.{sha,posted,fail}` and the two logs. Repair what
   failed (exit codes above); post what a script could not post (sulphur reply, o93/o225/o174 records).
   File o174's receipt once the step-cache commit is on ltx-rt and checked.
2. Reference 8 steps: when `post/qr8l.fast.done` exists, judge it as qr8p (make its sheets with sbs1007.sh). If it
   holds: one commit on the tip, `("reference", 8)` on EROS_MAX_V1_TURBO_MYSTIC_025 to `get_num_frames(15)` in
   policy.py and the test row `("v1tm025", {}, "reference", 8, 362, False)` -> True in
   test_sol_schedule_minimax_h3.py; host tests, `ttp checks --target origin/ltx-rt`, review lane on the head, one
   default-path device run (`god1007.sh <sha> <label> <new chain name>` with a plan
   `default=mystic025-r2v5-15s-8-portrait/1` and its spec file, as qdef4), then a copy of land1007.sh with the
   8-step values (schedule check: more than one sparse forward), which also replies to sulphur.
   If it does not hold: land nothing, numbers and sheet path to the coordinator and sulphur at once.
3. Text and start-frame kinds at 4 and 8 steps (qt4p qt4l qi4p qi4l qt8p qt8l qi8p qi8l) the same way, a kind only
   where both orientations hold. Text kinds: `SOL_DEFAULT_ON` side, never Turbo v1t or last-frame.
4. Final hand-off: the full table per cell, the Full-steps sizing from records, what is left.

## Host tests on an ltx-rt tree

    B=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t889 && source /home/smarton/fasth3/tt-metal/python_env/bin/activate && export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONPATH=$PWD:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 && python -m pytest --rootdir=. --confcutdir=. -q -p no:cacheprovider <test ids>
