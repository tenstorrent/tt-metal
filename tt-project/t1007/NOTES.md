# t1007 notes (current from run 3648; the worktree sits on the `-land` branch, so the notes live here)

Task: Sol against dense on 15 s Mystic clips (0.25 fuse, stem v1tm025), per job kind and step count, both
orientations; where a kind holds, its bound in `SOL_DEFAULT_ON_REF` goes from 10 s to 15 s, one commit a kind, landed
on ltx-rt with `ttp push --detach` from the `-land` branch. Deadline for a landing: 20:08 PST 11-29.

## Landed

- `85abbe68477` 04:55 PST 11-29: reference 4 steps to 15 s (qr4p 21.53 -> 20.38 s, qr4l 20.22 -> 19.28 s). Notes,
  sulphur reply and records posted (`t1007/land1007.{sha,posted}`).
- `0e37c03133a` 04:59 PST 11-29: the image step-cache default covers start-frame jobs only (o174; receipt filed in
  run 3648).
- `f3310443cce` 08:08 PST 11-29: reference 8 steps to 15 s (qr8p 37.82 -> 32.27 s, qr8l 36.36 -> 31.21 s;
  `t1007/land1007b.{sha,posted}`).
- `0d808657ad15` 15:29 PST 11-29: text 4 steps to 15 s on a t2va pipeline (qt4p 17.02 -> 15.94 s, qt4l 15.83 ->
  14.73 s; `t1007/land1007d.{sha,posted}`).
- `b4e392ce4336` 17:09 PST 11-29: start frame 4 steps to 15 s on a t2va pipeline (qi4p 17.61 -> 16.40 s, qi4l
  16.30 -> 15.27 s; `t1007/land1007e.{sha,posted}`, land1007e rc 0).
- Not landed: text 8 steps (a miss by the rules, run 3713 below) and start frame 8 steps (not rendered, run 3701).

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

## Run 3693 (15:02 PST 11-29 on): text 4 steps rebased over 4dd5215c522 and pushed again; rules for the open labels

- Why: land1007c ended 6 (14:53 PST): ltx-rt had moved to 4dd5215c522c (#1022: 10Eros-Max v1.0 Turbo 10 s text at 4
  steps runs its first 2 forwards at 896x512 by default) and that commit touches pipeline_minimax_h3.py. Nothing was
  pushed by land1007c.
- Rebase: 95cdecdec4626ebccb220c719da9c3c28853d194 (on 0177141a772, the head job 447 tested) -> rebased clean onto
  origin/ltx-rt 4dd5215c522ca005507889234727e1adc3a0d9cb (73251866825, range-diff `=`), then one test line changed ->
  head `0d808657ad15c2ee7e7045d699ed05737562a8df`. The test line: `test_the_full_resolution_stage_is_told_whether_a_
  lowres_stage_ran_before_it` now sets `MINIMAX_H3_LOWRES_STEPS=0` for its "no low-res stage" half, because 4dd5215c522
  made the Turbo 10 s 4-forward cell (the test's stand-in) a low-res default. pipeline_minimax_h3.py and policy.py
  carry the same patch as 95cdecdec46.
- Carry rule (coordinator update 14:55 PST): job 447's default-path pass (head 95cdecdec462, clip 15.93 s, 362
  frames, Sol schedule ddds, 1 sparse forward, no H3_SOL_ATTN in env) stands for head 0d808657ad15, with no new
  device job. Reason: the rebase had no conflict, and 4dd5215c522 adds one `LOWRES_DEFAULTS` entry keyed by the Turbo
  v1t header hash at 72 latent frames (and its tests); the Mystic 0.25 file has another header hash and a 15 s clip
  has other frame counts, so nothing my cell runs changed.
- Evidence on 0d808657ad15: host tests 411 passed (run 3693 out/clip-2.log); the new tests on base code: 7 failed,
  208 passed; two mutations of the `after_lowres=` pass-through each fail a test; `ttp checks --target origin/ltx-rt`
  4 checks passed (run 3693 checks.log), the 5 added tests rerun by hand 5 times, all passed; review lane pass (run
  3693 ponytail.json, head 0d808657ad15), 3 notes: the `self.task != "t2va"` test in `_sol_t2va_jobs` never decides;
  `_sol_t2va_jobs` is close to a copy of `_sol_ref_jobs`; the untouched ref2va branch has the low-res gap the t2va
  side closed (with MINIMAX_H3_LOWRES_STEPS=4 set by hand an 8-step ref2va text job without condition rows is looked
  up as ("text", 4)): a follow-up, not this commit. Added lines 104.
- Landed 15:29 PST 11-29: `0d808657ad15c2ee7e7045d699ed05737562a8df` is the head of origin/ltx-rt (landed note, reply to
  sulphur 1ecedb6628545830, o93 and o225 records posted by the script; `land1007d.{sha,posted}`). No gap-table row:
  the table is for the 10 s clip and #1007 owns no row.
- Landing: detached `land1007d` (run 3693, 15:26 PST) = `land1007d.sh 95cdecdec462...(tested) <run 3693> i
  0d808657ad15...(landing head)`: land1007c with the tested sha and the landing head apart. It passed its checks and
  started `ttp push --detach` at 15:27 PST (marker in `land1007d.marker`). It posts the landed note, the reply to
  sulphur and the o93/o225 records itself (`land1007d.{sha,posted,fail}`): send no second note. Exit 3 clip, head or
  review verdict; 4 push ended without landing; 5 VBench gate; 6 ltx-rt moved in the H3 files again (rebase, host
  tests, checks, lane, then land1007d again with the new landing head; job 447 stands while the rebase is clean and
  the cell's code is the same).

### Pass and miss rules for the labels still to judge (written 15:30 PST and committed as f4b37c8afba, before any of their numbers or clips were opened)

Labels: qi4p, qi4l (start-frame, 4 steps), qt8p, qt8l (text, 8 steps), qi8p, qi8l (start-frame, 8 steps); 15 s,
0.25 fuse, t2va pipeline, 3 seeds, dense against Sol as sulphur serves it (tau 1.13, 3 dense steps). The same lines
judged qr4, qr8 and qt4. A label passes only if every line holds; a kind and step count lands only if its portrait
and its landscape label both pass. These lines are not rewritten after a result.
1. Clips: all 6 timed clips there (3 dense, 3 Sol), the same frame count and size in both arms; the Sol clip time
   is under the dense one (no gain, nothing to land).
2. VBench, mean over the 3 seeds, each of subject consistency, background consistency, imaging quality: Sol minus
   dense is -0.010 or better, at three decimals as summ1007.py prints them.
3. Background ratio (Sol over dense, per seed; `-` = no textured static background, not counted): up to 1.15 passes
   on the number. Over 1.15 and up to 1.30: passes only if that seed's crop sheet and side-by-side show the static
   background holding still in the Sol arm as in the dense one. Over 1.30 on any seed: a miss, whatever the look.
4. Audio (audio.txt): every Sol seed's verdict is `level` (within 1 LU of the dense clip of the same seed after
   export, loudness range and crest not under it by more than the seed spread).
5. Look, each seed's frame sheet and side-by-side: the same scene and motion as dense frame for frame, no seams, no
   blocks, no swim or shimmer in the static background that dense does not have. One seed with visible swim is a miss
   (user's rule, message id 1532: "A speed gain that makes the background swim does not ship.").
A miss: no landing for that kind and step count. Its numbers and playable side-by-side mp4s (dense left, Sol right,
labelled) under /home/smarton/fasth3/private/ go to the coordinator as a proposal, and the numbers and sheet path to
sulphur. A pass in both orientations: its own table entry in `policy.SOL_DEFAULT_ON_T2VA` (("image", 4), ("text", 8),
("image", 8)), one commit, tests that fail on base, host tests, checks, lane, one default-path device clip on the
exact head (`god1007.sh <sha> <label> j`, next chain names j k l), then a copy of land1007d.sh.

- State at 15:32 PST: qi4p rendered (job 454, 15:24 PST): clip 17.61 -> 16.40 s, background ratio 1.14, -, 1.14, audio
  level 3 of 3 (read after the rules were committed); its VBench is in exabox job 244292; qi4l waits for a submit place (FastH3's
  limit of two waiting jobs on blx04; the chain retries by itself); qt8p, qt8l, qi8p, qi8l not started. chain1007q2,
  fastq1007a and watch1007 (run 3660) are alive.
- Wake probe: `bash tt-project/t1007/wake1007d.sh /home/smarton/fasth3/tt-metal/tt-project/state/runs/3693 1796000400 "qi4p qi4l"`
  (0 when land1007d failed, when qi4p and qi4l are scored, when chain q ended, or at 17:00 PST).
- Run cap (coordinator, 14:55 PST): if labels are still open when the third run after 3693 ends, the first line of
  that hand-off says so.
- Next run: `cat tt-project/t1007/land1007d.{sha,posted,fail}`; `python3 -I tt-project/t1007/summ1007.py qi4p qi4l`,
  the sheets `sbs/qi4*`, judged by the rules above. At 17:00 PST decide what of the 8-step labels can still land by
  20:08 PST; stop the rest (`ttp detach --stop chain1007q2`, `tt-device-mcp kill <queued id>`, remove
  `first.<label>`) and say so.

## Run 3701 (16:02 PST 11-29 on): start frame 4 steps holds, its default is on the way; start frame 8 steps stopped

Verdict by the rules as written (run 3693's section, commit f4b37c8afba; nothing rewritten):
- `qi4p` (768x1344): clip 17.61 -> 16.40 s; VBench means subject 0.885 -> 0.884, background 0.908 -> 0.909, imaging
  0.713 -> 0.713; background ratio 1.14, -, 1.14 (seed 1 has no textured static background); audio level 3 of 3;
  sheets alike. Pass.
- `qi4l` (1344x768): clip 16.30 -> 15.27 s; VBench 0.930 -> 0.930, 0.928 -> 0.927, 0.739 -> 0.740; background ratio
  1.16 (1.155), 1.10, 1.09; audio level 3 of 3. Seed 0 is over the 1.15 line, so rule 3 sends it to the look: its
  crop sheet and two strips of 6 consecutive frames (`sbs/qi4l.s0.strip100.jpg`, `sbs/qi4l.s0.strip300.jpg` in the
  sheet folder, dense above Sol) show the background as in dense. Pass.
- Rule 1: all 12 clips have 362 frames and the same size per orientation (ffprobe, `state/runs/3701/look.sh`).

Commit `b4e392ce43360bccf427315d3c661f01d935c44b` on the `-land` branch, one commit on origin/ltx-rt 0d808657ad15:
`("image", 4): get_num_frames(15)` beside the text entry in `policy.SOL_DEFAULT_ON_T2VA`; 17 added lines.
- Host tests: test_sol_schedule 165 passed (with the base policy.py 1 failed:
  `[/models/v1/v1tm025.safetensors-env8-image-4-362-True]`); the other five files 254 passed (`out/clip-1.log`).
- `ttp checks --target origin/ltx-rt` from the worktree: 4 checks passed (`state/runs/3701/checks.log`; its rerun of
  the added tests collects none of them, as before).
- Lean-code lane (opus, tt-ponytail-review): pass, `state/runs/3701/ponytail.json`; 7 mutations each failed a test;
  the default path gives the measured schedule (`ddds`); one note: the "image" case of the low-res test cannot
  happen in a real run (a job with condition rows never takes the low-res stage); kept, it is one parameter.

Detached from run 3701 (`state/runs/3701/<name>.{log,rc}`):
1. `chain1007j` (god1007.sh b4e392ce4336 qdefi4 j; plan `qdefi4.plan`: one default-arm clip of
   t2va-mystic025-i2v-15s-4-portrait). blx04-submit.sh refuses it while another t1007 job waits or runs, so it goes
   in when job 468 (qt8p) has ended; `first.qdefi4` then holds chain q's next label back until chain j is over.
2. `land1007e` (land1007e.sh b4e392ce... <run 3701> j b4e392ce...): land1007d.sh for this cell. Exit codes as
   land1007d (3 clip or worktree or lane verdict, 4 push, 5 VBench gate, 6 ltx-rt moved in the H3 folder: rebase,
   host tests, checks, lane on the new head, then `land1007e.sh <tested sha> <new run dir> j <new head>`; the passed
   clip stands across a clean rebase over another cell's entry). It posts the landed note, the reply to sulphur and
   the o93/o225 records itself: send no second one. Receipts: `t1007/land1007e.{sha,posted,fail}`.
3. `watch1007e` (watch1007.sh 1796011680 qt8p qt8l): run 3660's watcher was stopped and started again with the two
   labels still open, so that it posts no "numbers only" note for labels that never render.

Stopped at 16:26 PST: start frame 8 steps (`qi8p`, `qi8l`). Three t1007 jobs were ahead of them (qt8p, the
default-path clip, qt8l), one at a time behind other projects' jobs at about 20 minutes a turn: scored near
19:00 PST, then at least 70 minutes of judging, tests, lane, default-path clip and push: past 20:08 PST. Nothing of
them was rendered or queued. How: `taken-qi8p` and `taken-qi8l` hold `stopped`, so chain q skips both (its results
file prints "exabox has it, skipped": that is this stop, no exabox job exists). fastq1007a will write `8` to their
`post/<label>.fast.done` (no clips). To run them later: remove the two `taken-` files and start a chain for them.

Kept: text 8 steps (`qt8p` = broker job 468, queued 16:01 PST; then `qt8l`). Rules unchanged. Wake probe:
`bash tt-project/t1007/wake1007e.sh <run 3701's folder> 1796007000 "qt8p qt8l"` (0: land1007e ended non-zero, or both
labels have their verdict steps, or chain q ended, or 18:50 PST passed: after that a text 8 landing cannot make
20:08 PST, so stop what is not scored: `ttp detach --stop` chain q (detach name chain1007q2, run 3660),
`tt-device-mcp kill` its queued job, remove `first.<label>`).

Next step when both are scored: `python3 -I tt-project/t1007/summ1007.py qt8p qt8l`, the sheets
`sbs/qt8*.{frames,crop}.jpg`, the verdict by the rules. Both pass: `("text", 8): get_num_frames(15)` in
`policy.SOL_DEFAULT_ON_T2VA` in its own commit on the ltx-rt tip (after the start-frame commit landed), test rows that
fail on base (the 8-step text row at 362 frames is `False` today), host tests, checks, lane, `god1007.sh <sha> qdeft8
k` with a plan `default=t2va-mystic025-t2v-15s-8-portrait/1` (expect flags `dddsssss`, 5 sparse forwards), then a
copy of land1007e.sh with those values. A miss: no landing; numbers and side-by-side mp4s to the coordinator, numbers
and sheet path to sulphur. Then the final hand-off (table per cell, Full-steps sizing from the 06:50 PST section).

## Run 3713 (18:37 PST 11-29 on): text 8 steps is a miss by the rules; proposal sent, nothing landed; final hand-off

Coordinator update of about 18:40 PST (acked): #997 found on 20 seeds that Sol at 8 steps blurs print on a moving
object on these weights (ref2va, 6 s and 10 s), so a 3-seed pass cannot clear a text 8-step default at 15 s: no
landing from qt8p/qt8l, no more renders for them; report the rows as a proposal with playable pairs. The coordinator
queues the landing itself if #997's can check on a t2va pipeline passes.

Verdict by the rules as written (run 3693's section, commit f4b37c8afba; nothing rewritten), dense -> Sol, 3 seeds:
- Rule 1 holds: all 12 clips 362 frames at 24 fps, 768x1344 or 1344x768; Sol is faster.
- `qt8p` (768x1344): clip 30.44 -> 24.76 s (dense forward 3345 ms, sparse 2201 ms, 5 sparse of 8); VBench means
  subject 0.861 -> 0.868, background 0.905 -> 0.904, imaging 0.783 -> 0.786 (rule 2 holds); background ratio 0.86,
  -, 1.13 (rule 3 holds; seed 1 has no textured static background); audio: seed 1 Sol 1.4 LU under dense after
  export, `still quieter`, level on 2 of 3: rule 4 misses.
- `qt8l` (1344x768): clip 29.16 -> 23.68 s (3344 ms, 2221 ms); VBench subject 0.892 -> 0.892, background 0.915 ->
  0.902 (-0.013; per seed -0.013, -0.027, +0.001): rule 2 misses; imaging 0.790 -> 0.793; background ratio 1.19,
  1.07, 1.12 (seed 0 goes to the look: its crop shows the wall as in dense); audio: seed 0 Sol 1.5 LU under dense,
  level on 2 of 3: rule 4 misses.
- Look (AI on stills `sbs/qt8*.{frames,crop}.jpg`, nobody played the clips): same scenes and motion, stone and brick
  walls alike, no seams or blocks. Sign and chalkboard lettering differs between the arms; on qt8p seed 1 the Sol
  clip gives the walking woman glasses that dense does not have.
- So both orientations miss, whatever #997's can check says: these rows cannot land the cell by themselves.
- Time split (reconciles to 0.01 s): qt8p dense = encoder 0.20 + audio 0.07 + set-up 0.17 + forwards 26.75 +
  decode 3.15 + other 0.10 = 30.44 s; Sol = 0.21 + 0.07 + 0.24 + 21.00 (3 x 3334 + 5 x 2201 ms) + 3.15 + 0.08 =
  24.75 s against 24.76 s on the clock. qt8l dense forwards 26.75 s of 29.16 s; Sol 21.13 s of 23.68 s.

Sent: the proposal `ttp note` to the coordinator and the numbers with the sheet path to sulphur (note
e2947bbc06fa2dad, a reply to 77fab95792b0a9ad). Playable pairs, dense left, Sol right, labelled in the picture, no
audio: `/home/smarton/fasth3/private/sol-mystic-15s-sheet/play/qt8{p,l}.s{0,1,2}.mp4` (362 frames, 24 fps; made by
`fasth3-cpu python3 -I tt-project/t1007/sbs1007.py <label>=<cell> ...`, detached as `sbs1007` in run 3713, rc 0).

In-tree at 15 s on the 0.25 fuse after this task: reference 4 and 8 steps (ref2va), text 4 and start frame 4 steps
(t2va) run Sol by default. Text 8 steps on a t2va pipeline runs Sol by default up to 10 s (the preset bound
`SOL_DEFAULT_ON["10eros-max"]`) and dense at 15 s; start frame 8 steps the same. Sulphur's explicit `H3_SOL_ATTN=1`
still runs Sol on both at 15 s.

Left, each only on an order:
- Text 8 steps at 15 s: #997's can check on a t2va pipeline, then more than these 3-seed rows (they miss on audio
  and on landscape background consistency by their own rules).
- Start frame 8 steps at 15 s: nothing rendered (`taken-qi8p`, `taken-qi8l` hold `stopped`); #997 took the
  start-frame 8-step default out at 6 s and 10 s on ref2va, so 15 s has no case today.
- Nothing of this task runs: chain q, fastq1007a, the watchers and land1007e all ended with rc 0.
