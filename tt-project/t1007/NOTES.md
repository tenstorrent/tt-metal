# t1007 notes (current from run 3648; the worktree sits on the `-land` branch, so the notes live here)

Task: Sol against dense on 15 s Mystic clips (0.25 fuse, stem v1tm025), per job kind and step count, both
orientations; where a kind holds, its bound in `SOL_DEFAULT_ON_REF` goes from 10 s to 15 s, one commit a kind, landed
on ltx-rt with `ttp push --detach` from the `-land` branch. Deadline for a landing: 20:08 PST 11-29.

## Landed

- `85abbe68477` 04:55 PST 11-29: reference 4 steps to 15 s (qr4p 21.53 -> 20.38 s, qr4l 20.22 -> 19.28 s). Notes,
  sulphur reply and records posted (`t1007/land1007.{sha,posted}`).
- `0e37c03133a` 04:59 PST 11-29: the image step-cache default covers start-frame jobs only (o174; receipt filed in
  run 3648).

## State at 06:50 PST 11-29 (run 3648)

Reference 8 steps: commit `f3310443cce7` on the task branch (one commit on ltx-rt 0e37c03133a): `("reference", 8)`
on EROS_MAX_V1_TURBO_MYSTIC_025 to `get_num_frames(15)`. Host tests 313 passed (the row
`[v1tm025-env21-reference-8-362-True]` fails on the base policy.py), `ttp checks --target origin/ltx-rt` 4 passed
(its rerun of the added test collects no H3 test: run by hand 5 times, 33 passed each), review lane pass
(`state/runs/3648/ponytail.json`, one minor finding: the policy.py comment says the landscape VBench is level while
those rows were still scoring; left as is because the landing is gated on them).
Three jobs run detached in run 3648 (`state/runs/3648/<name>.{log,rc}`):

1. `chain1007f` (god1007.sh f3310443cce7 qdef8 f): the default-path clip (H3_SOL_ATTN unset) of
   mystic025-r2v5-15s-8-portrait on the landing head; goes ahead of chain q's next label (`t1007/first.qdef8`).
2. `land1007b` (land1007b.sh): waits for chain f, checks its clip shows the Sol schedule (362 frames, `dddsssss`, 5
   sparse forwards), waits for `post/qr8l.fast.done`, checks the three landscape VBench means are within 0.01 of
   dense, pushes, posts the `landed:` note, the sulphur reply and the o93/o225 records, writes
   `t1007/land1007b.{sha,posted}`. Exit 3: clip missing or not Sol, or the worktree is not clean at the tested sha.
   4: push ended without landing. 5: the VBench gate (look at `post/qr8l.vb.txt` and the sheets, then push by hand
   or drop the commit and tell the coordinator and sulphur). 6: ltx-rt changed the H3 pipeline folder or the two
   test files (rebase, host tests, checks, lane, then the push). Reason in `t1007/land1007b.fail`.
3. `watch1007` (watch1007.sh): per text or start-frame label, once scored: its sheets, a `ttp note` with its
   numbers, a progress result; o93/o225 records every 100 minutes. Ends at 13:05 PST at the latest.

Wake probe: `bash tt-project/t1007/wake1007.sh <run 3648's folder> 1795986300` (0: land1007b ended non-zero, or the
8 text and start-frame labels are scored, or chain q ended and what it rendered is scored, or 13:05 PST passed).

Verdicts (5 image references, 3 seeds, dense -> Sol; `python3 -I tt-project/t1007/summ1007.py <label>...` prints them):
- reference, 4 steps: `qr4p` 21.53 -> 20.38 s, VBench means subject 0.8596 -> 0.8615, background 0.9146 -> 0.9060,
  imaging 0.6915 -> 0.6932, background ratio 1.10, -, 1.00, audio level 3 of 3. `qr4l` 20.22 -> 19.28 s, VBench
  0.9278 -> 0.9272, 0.9306 -> 0.9306, 0.7387 -> 0.7402, background ratio 1.04, 0.98, 0.95, audio level. Landed.
- reference, 8 steps: `qr8p` 37.82 -> 32.27 s (dense forward 4030 ms, sparse 2981 ms, 5 sparse forwards), VBench
  0.8627 -> 0.8625, 0.9063 -> 0.9090, 0.6976 -> 0.6978, background ratio 1.11, -, 0.90, audio level 3 of 3.
  `qr8l` 36.36 -> 31.21 s (4029 ms, 2995 ms), background ratio 1.06, 1.00, 0.94, audio level 3 of 3, frames and
  crops the same; its VBench: 2 of 6 clips scored at 06:47 PST, the other 4 in exabox job 244123.
- Files per label: `/home/smarton/fasth3/data/t1007/post/<label>.{table.txt,vb.txt,bg.jsonl,fast.done}`,
  `post/audio/<label>/audio.txt`; sheets `/home/smarton/fasth3/private/sol-mystic-15s-sheet/sbs/` (made with
  `fasth3-cpu bash tt-project/t1007/sbs1007.sh <label> <cell>`; watch1007 makes them for the labels below).

Rows left render in chain `chain1007q` (run 3618): qt4p (blx04 job 362, queued 06:09 PST) qt4l qi4p qi4l qt8p qt8l
qi8p qi8l. Their verdict steps run by themselves in `fastq1007.sh` (detached in run 3628).

Full-steps sizing (records only): at 15 s, 768x1344, 5 image references a dense forward takes 4.03 s and a sparse one
2.98 s (qr8p), so 1.05 s a sparse forward. Full steps is 50 steps: with 3 dense steps 47 sparse forwards, about 49 s
a clip if a step is one forward. No Full-steps 15 s clip time and no Sol quality row at 50 steps is on record.

## Next steps

1. Read `t1007/land1007b.{sha,posted,fail}` and `state/runs/3648/land1007b.log`. Repair by exit code; post what the
   script could not post.
2. `python3 -I tt-project/t1007/summ1007.py qt4p qt4l qi4p qi4l qt8p qt8l qi8p qi8l`, then look at
   `sbs/<label>.s{0,1,2}.frames.jpg` (crops where a background ratio is over about 1.15). A kind and step count
   lands only where both orientations hold: VBench means within 0.01 of dense, no swim, audio level, frames the same.
   Text and start-frame jobs run on a t2va pipeline: their bounds are on the `SOL_DEFAULT_ON` side (never Turbo v1t,
   never last-frame). One commit a kind and step count with its test row, host tests, `ttp checks --target
   origin/ltx-rt`, the review lane on the exact head, one default-path device run (`god1007.sh <sha> <label> <new
   chain name>`; names used: a b d e q f; plan `default=<cell>/1`), then a copy of land1007b.sh.
   A kind that does not hold: land nothing, numbers and sheet path to the coordinator and sulphur at once.
3. Final hand-off: the full table per cell, the Full-steps sizing above, what is left. Budget left for the task at
   06:50 PST: about $20.

## Host tests on an ltx-rt tree

    B=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t889 && source /home/smarton/fasth3/tt-metal/python_env/bin/activate && export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONPATH=$PWD:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 && python -m pytest --rootdir=. --confcutdir=. -q -p no:cacheprovider <test ids>

## State at 07:40 PST 11-29 (run 3651, woken by the coordinator's 07:35 PST update)

Nothing needed repair. The three detached jobs in run 3648 (`chain1007f`, `land1007b`, `watch1007`) are alive and
untouched; the worktree is clean at f3310443cce7 and ltx-rt has not moved under the commit.

- Landing gate of reference 8 steps: all 6 landscape clips (`qr8l`) have VBench rows in
  `/home/smarton/fasth3/data/t1007/post/vb/qr8l.*.fast.log`. The scoring tool rescored by itself, on blx04's 4 places
  (07:04-07:23 PST), the 4 clips exabox job 244123 lost. Means dense -> Sol: subject 0.9298 -> 0.9305, background
  0.9287 -> 0.9285, imaging 0.7459 -> 0.7448: inside the gate (Sol minus dense >= -0.01).
- `land1007b` now waits only for the default-path clip: blx04 job 369 (`qdef8.1`, submitted 06:54 PST), queued behind
  sulphur's job 365 and task 1013's job 368 at 07:37 PST. Its log is empty until that clip ends.
- Why 244123 failed: the node, not the list. bh-glx-120-a09u08 had 5 G of 566 G host memory available at the job's
  start (`[fh-job 14:45:26] only 5 G of host memory available (need 64 G)`, UTC), the job ran on, two scorers ended
  on signal 9 (rc=-9 after 315 s and 370 s), the job's deadline ended the third (rc=-15) and the fourth never
  started (`SCORE_DONE scored=0 of 4`). Output: `tt-project/state/fasth3-score/exabox/261129-140345-e2b8ae/b1/slurm-244123.out`.
  Tool gap handed to the coordinator: `fasth3-score-exabox` runs a batch on although its pre-step says host memory is
  short, and its node choice does not look at host memory.
- `qt4p` (text, 4 steps, portrait) is scored: clip 17.02 -> 15.94 s, VBench subject 0.858 -> 0.859, background
  0.900 -> 0.901, imaging 0.764 -> 0.764; background ratio 1.06, not measurable, 1.25 (seed 2: one frame pair at
  1.93 px carries part of it). Looked at `sbs/qt4p.s2.crop.jpg` and `sbs/qt4p.s2.spike.jpg` (frames 168-188): dense and
  Sol look the same in stills. The text 4-step verdict still needs `qt4l`, which chain q submits after job 369.

Wake probe unchanged: `bash tt-project/t1007/wake1007.sh /home/smarton/fasth3/tt-metal/tt-project/state/runs/3648 1795986300`.
Next steps unchanged from the 06:50 PST section.

## Run 3660 (09:23-09:45 PST 11-29): chain q was cancelled in the queue, second launch

- land1007b ended 0: reference 8 steps is on ltx-rt (f3310443cce, 08:08 PST), landed note, reply to sulphur and the
  o93/o225 records done by the script. Nothing to repair. watch1007 of run 3648 ended 0.
- Chain q's first launch ended 09:21 PST with fail=2 and only qt4p rendered. Jobs 383, 388, 393 (qt4l) and 396, 400,
  402 (qi4p) were each cancelled while queued: broker log `[CANCELLED before it started] cancelled by smarton`,
  server.log `KILL job_id=383 (cancelled) requested by smarton` at 08:58:07 PST (383 had waited 24 min; the others
  3-30 s). The same hit every queued smarton job on blx04 from 08:58 PST (tasks 983, 997, 1013, 1020, Quad's 382 and
  384). Cause (coordinator update 09:38 PST): sulphur's window 6225, ordered by the user in sulphur's chat at 08:49 PST
  (FastH3 and Quad pause their blx04 jobs while sulphur reloads its server, fills the kernel cache and moves blx04 to
  ltx-rt 0e37c03133a). Its loop cancelled our queued jobs. It shows as sulphur's live job `window6225`
  (`hold_window.sh`) in `ttp machines activity blx04`; sulphur expects to end it about 10:30 PST, 11:30 PST at the
  latest. Since 09:36:40 PST `fasth3-blx04-users-first` (run by device-lint in every blx04-submit.sh) exits 75 while
  it is live. Never work around it; never touch sulphur's jobs.
- Second launch, detached in run 3660 (names chain1007q, fastq1007a, watch1007):
  `env T1007_IDLE=1 T1007_OUT=out025 T1007_FAILS_STOP=2 bash tt-project/t1007/chain1007.sh q bc83f80b9d3c... qt4l qi4p qi4l qt8p qt8l qi8p qi8l`
  T1007_IDLE=1 (new in chain1007.sh): while `fasth3-blx04-users-first` exits 75 (a hold or the window) the chain
  waits 2 min and looks again; that wait uses no try, counts against nothing and ends only at 20:08 PST. A job
  cancelled in the queue uses no try either (at most 40 a chain, line `cancelled in the queue` in
  chain1007q.results), 6 tries a label, state keys `<label>.i<n>`. The first version of the switch (submit only into
  an empty broker) ran 09:35-09:44 PST as detached job chain1007q; I stopped it by its pid (rc 137, no job of its
  own had started; one submit refused by the window at 09:40 PST) because after the window it would have waited for
  an empty broker while other tasks queue. The running chain is detached job chain1007q2 (same chain name q, same
  state and results files).
  `env FASTQ_ONLY_A=1 bash tt-project/t1007/fastq1007.sh <the 7 labels>` (new switch: verdict steps
  only, beside the old instance of run 3628, which ends after its last motion-smoothness pair). The stale marks of the
  7 labels (post/<l>.fast.done, post/<l>.done, chain1007q.{qt4l,qi4p}.end) were removed first.
  `watch1007.sh 1796011680 <the 7 labels>` makes the side-by-sides and a note per scored label.
- Wake probe: `bash tt-project/t1007/wake1007.sh /home/smarton/fasth3/tt-metal/tt-project/state/runs/3648 1795987800 "qt4l qi4p qi4l"`
  (0 when qt4l, qi4p and qi4l are scored, when all are, when the chain ended, or at 13:30 PST).
- Next run: `python3 -I tt-project/t1007/summ1007.py qt4p qt4l qi4p qi4l`, look at `sbs/<label>.s*.crop.jpg` in the
  sheet, verdict per kind (both orientations). Text 4 steps holds: raise the t2va side for stem v1tm025 at 4 steps
  (never Turbo v1t, never last-frame) to get_num_frames(15) in its own commit with a host test failing on base, then
  copy land1007b.sh for the landing (checks --target origin/ltx-rt, ponytail lane, one default-path job, ttp push,
  landed note, reply to sulphur 77fab95792b0a9ad). Landing deadline 20:08 PST 11-29: if a kind's rows are not scored
  by about 17:00 PST, stop it and say so. The sheet's rows.json is refreshed by `rowsq1007.py --note` only at the end
  of lane A: run it by hand if the sheet is needed earlier.
- qt4p (portrait text, 4 steps) so far: clip 17.02 -> 15.94 s; VBench subject 0.858 -> 0.859, background 0.900 ->
  0.901, imaging 0.764 -> 0.764 (worst seed -0.005); background ratio 1.06, -, 1.26 (seed 2: look at
  sbs/qt4p.s2.crop.jpg before the verdict); audio -0.2 LU.

## Run 3677 (12:55-14:15 PST 11-29): text 4 steps holds, its default is on the way to ltx-rt

- Verdict, 0.25 fuse, text 4 steps, 15 s, t2va pipeline (cell mystic-t2v-15s-4): holds in both orientations.
  qt4p 768x1344 (job 362): clip 17.02 -> 15.94 s; VBench subject 0.858 -> 0.859, background 0.900 -> 0.901, imaging
  0.764 -> 0.764; background ratio 1.06, - (no textured static background), 1.26; audio -0.2 LU, level 3 of 3.
  qt4l 1344x768 (job 428): clip 15.83 -> 14.73 s; VBench subject 0.893 -> 0.892, background 0.920 -> 0.911 (per seed
  -0.006, -0.005, -0.013), imaging 0.778 -> 0.780; background ratio 1.11, 1.06, 1.15; audio -0.1 LU, level 3 of 3.
  Side-by-sides (sheet `sbs/qt4p.*`, `sbs/qt4l.*`): same frames, no seams or swim.
- Code: one commit on the `-land` branch, head `95cdecdec4626ebccb220c719da9c3c28853d194` on origin/ltx-rt
  0177141a772: new table `policy.SOL_DEFAULT_ON_T2VA` (0.25 fuse header hash: ("text", 4) -> get_num_frames(15)), read
  by `_sol_t2va_jobs` on a t2va pipeline only; `_is_sol_dense_step(..., after_lowres=)` keeps the steps a low-res first
  stage leaves out of it. The ref2va table's text entry stays at 10 s (rows were rendered on a t2va pipeline only).
  Not touched: 8 steps, start-frame, last-frame, the 0.75 fuse, Turbo v1t. Off switch H3_SOL_ATTN=0.
  Earlier heads of the same commit: 787fbd90241 (review 1 failed it: with MINIMAX_H3_LOWRES_STEPS=4 an 8-step text
  job matched ("text", 4)), 9a2b30b6468 (review 2: logic right, no test of the after_lowres pass-through).
- Evidence on 95cdecdec46: host tests 411 passed (test_sol_schedule, test_policy, test_lowres_steps,
  test_trace_release, test_decode_order, unit/test_h3_audio_ccl_preparation); the new sol-schedule test fails on base
  (2 failed, 153 passed); dropping either `after_lowres=` argument fails a test; `ttp checks --target origin/ltx-rt
  --worktree <t1007>` passed (run 3677 checks.log; run it from the worktree or with --worktree: from tt-project/ it
  checks the project root); review lane pass (run 3677 ponytail.json), one note left: the table matches the file's
  header hash only, as SOL_DEFAULT_ON_REF does, so an adapter pipeline loaded over a v1tm025 file would get it too.
- Default-path run: detached `chain1007i` (run 3677) = `god1007.sh 95cdecdec462... qdeft4 i`, one clip of
  t2va-mystic025-t2v-15s-4-portrait with H3_SOL_ATTN unset (plan `qdeft4.plan`). Jobs 442 (head 787fbd90241) and 444
  (head 9a2b30b6468) were mine, still queued, and I cancelled them when the head changed (chains g and h stopped).
  `ttp detach --stop` of a god1007 chain leaves `first.qdeft4` and the queued broker job behind: remove the first,
  `tt-device-mcp kill <id>` the second.
- Landing: detached `land1007c` (run 3677) = `land1007c.sh 95cdecdec462... <run 3677> i`: waits for chain i, checks
  the clip (362 frames, Sol schedule, 1 sparse forward, flags ddds, no H3_SOL_ATTN in env), the qt4l VBench gate, the
  worktree head, the review verdict of that head and that ltx-rt did not move in the H3 files, then `ttp push
  --detach`, the landed note, the reply to sulphur and the o93/o225 records (`land1007c.{sha,posted,fail}`).
  Exit 6 (ltx-rt moved in the H3 files): rebase the commit, host tests, checks, review lane and a new default-path
  chain (next name j), then land1007c again.
- Still open: start-frame 4 steps (qi4p, qi4l), text 8 steps (qt8p, qt8l), start-frame 8 steps (qi8p, qi8l). Chain
  `chain1007q2`, `fastq1007a` and `watch1007` (run 3660) are alive; q2 waits behind qdeft4 and then submits qi4p.
  A kind not scored by about 17:00 PST is stopped (`ttp detach --stop chain1007q2`, cancel its queued job) and said so.
- Wake probe: `bash tt-project/t1007/wake1007c.sh /home/smarton/fasth3/tt-metal/tt-project/state/runs/3677 1796000400 "qi4p qi4l"`
  (0 when land1007c failed, when qi4p and qi4l are scored, when chain q ended, or at 17:00 PST).
- Next run: `cat tt-project/t1007/land1007c.{sha,posted,fail}`; `python3 -I tt-project/t1007/summ1007.py qi4p qi4l`,
  look at `sbs/qi4*.crop.jpg`; a start-frame default would need its own table entry (("image", 4)) and its own
  default-path cell. The final hand-off's chat message needs the per-cell table, the sheet path, each landed sha with
  its PST time, what is left, and the Full-steps 15 s portrait reference sizing from the 06:50 PST section above.
