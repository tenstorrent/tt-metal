# Task 1520: ErosMax colour trims at the other served two-pass shapes

Branch `ttp/t1520-erosmax-colour-trims-the-other-served-le`, based on ltx-rt 7855d92e9333. Obligation o569.

## Pass lines (written 2026-12-08 11:05 EST, before any clip of this task was rendered or opened; never rewritten)

For each shape, ErosMax v1t, two passes (8 small + 3 full, learned upscaler, LCM), hedgehog ex4 start picture,
seeds 42, 43 and 44, trims on (arm 2p) against its trims-off twin (arm 2o = 2p with MINIMAX_H3_CHROMA_RAMP_TRIM=0)
from the same noise, same job, same box:

1. Colour: chroma magnitude against the start picture within 0.98 to 1.02 at frames 0, 8, 24, 120 and the last
   frame (n-1; a clip shorter than 121 frames has no frame 120 and is read at 0, 8, 24 and last), on every seed.
2. Luma: mean luma of each of those frames within 0.5 grey level of the twin's.
3. Still-pixel flicker not worse than the twin: at most 1.03 x the twin's, luma and chroma each.
4. Frame-0 sharpness not worse than the twin: at least 0.99 x the twin's.

A shape needs the trims when its trims-off clip is beyond 1.02 at any of line 1's frames on any of the three
seeds. A shape with no ramp beyond 1.02 gets a note and no change. A shape that needs them lands when lines 1-4
hold on all three seeds; a shape that needs them and fails a line does not land and is reported with its rows.

Definitions, fixed with the lines (script `tt-project/t1520/rows1520.py`, on the raw yuv420 output, limited range):
- chroma magnitude of a frame: the tree's own `chroma_ramp._magnitude` (mean hypot(U-128, V-128) inside the 8 px
  border); of the start picture: the tree's own `chroma_ramp._picture_magnitude`. The row is frame / picture.
- luma: mean Y of the whole frame.
- still pixels: the quarter of the 16x16 luma blocks whose block mean moves least over the clip (lowest temporal
  standard deviation of the block mean in the trims-off twin; the same blocks for both arms). Flicker: mean
  |frame t - frame t-1| over those pixels and all frames, for Y, and for U and V (the same blocks on the chroma
  grid).
- frame-0 sharpness: variance of the 4-neighbour Laplacian of frame 0's Y. Read too against the start picture's Y
  (sharpness ratio, mean luma difference, highlights (picture Y > 180) and shadows (picture Y < 60) apart).
- A number is quoted only after the frame-difference video and crops show the same thing.

## Shapes (FastH3's two-pass list, /home/smarton/fasth3/private/two-pass-shapes/TABLE-SHAPES.txt)

1344x768: 4, 5, 6, 8, (10 listed already), 15 s. 768x1344: 4, 5, 6, 8 s. 768x768: 4 (if still on the list), 8, 10,
15 s. Cells of the spec: 5s, 15s (1344x768), portrait (768x1344), square (768x768); 1344x768 at 4, 6, 8 s are extra rows.
List tuples: `(seconds, width, height, 8, low_w, low_h, 3)`, low sizes 896x512, 512x896, 512x512.

## Design

- Commits, one per shape, stacked in job order on the ltx-rt tip: 5 s, 15 s, portrait, square, extras (16:9 4/6/8 s).
  The coordinator's small yuv420-gate test (follow-up 15719) rides in the first.
- Every device job runs on the top of that stack (all shapes listed) and renders both arms per seed from the same
  noise: 2o is step 2's read and the twin, 2p is step 3's rows. A shape whose 2o clips show no ramp gets its commit
  dropped (then the landed head differs from the tested one by that dropped list entry; say so).
- A shape lands the minute its rows pass (push the stack up to its commit), then `landed:` note and note to sulphur.
- Until task 1519's verdict arrives, a shape lands with both trims as at 10 s.
- Lean cuts 7c711cd14fb4 (task 1505, review 1518) were not on ltx-rt at 10:55 EST: rebase when they are.

## Job plan (written before the first submit)

4 jobs, all on blx04 through its broker (600 s limit, budget 570, preemptable, exit 7 resumes), about 24 box-minutes:
- J1 1344x768 5 s + 15 s (est. 360 s)
- J2 768x1344 4, 5, 6, 8 s (est. 385 s)
- J3 768x768 (4), 8, 10, 15 s (est. 360 s)
- J4 1344x768 4, 6, 8 s (est. 335 s)
Per shape: one untimed warm-up clip, then seeds 42, 43, 44 each as 2o and 2p. Under the 8 jobs / 2 box-hours line,
so no second box. No timing is read from these jobs.

## State

- 11:05 EST: nothing rendered. Next: code commits, job kit in `tt-project/t1520/`, data in
  `/home/smarton/fasth3/data/t1520`, device-lint, chain launch.
- Job form to copy: `tt-project/t1318/run1318.sh` + `tt-project/t1253/drive_t1253.py` (handles sizes and lengths;
  needs arm 2o added). Task 1519's driver is 1344x768 10 s only. Build for the tip:
  `/home/smarton/fasth3/data/builds/1544d8031e07`. Start pictures: `/home/smarton/fasth3/data/t1253/frames/ex4-first-<W>x<H>.png`.
- 11:30 EST: still nothing rendered. Done by three helpers: (1) shape commits A 6ea0f5c3c8bf (5 s), B 23501e8128d1
  (15 s), P 3e1e01077b55 (portrait), S fe4f069a5d00 (square), X 50b83c6e3d63 (16:9 4/6/8 s) on the OLD base
  7855d92e9333; (2) job kit in `tt-project/t1520/` (drive_t1520.py, run1520.sh, prep1520.sh, chain1520.sh,
  blx04-submit.sh, plan-j1..4.txt, spec-j1..4.txt, HEAD.sha), data staged in `/home/smarton/fasth3/data/t1520`,
  lint rc 0 for all four specs (host name for device-lint: g15blx04), nothing submitted; (3) `rows1520.py`
  (rows, sheet) and `video1520.sh`, self-tested.
- Coordinator update 11:13 EST: the yuv420-gate test is retired. Instead commit C0 of its own on the ltx-rt tip
  (bb3645e89ac9, has the lean cuts 5bcd3f6c3bd6): drop the yuv420 check and its docstring sentence in
  `_decode_on_frames`; `test_chroma_ramp_trim_is_only_for_the_listed_two_pass_start_picture_job` keeps one negative
  row per branch; policy.py comments lose the 'Any other value, or unset' clauses. CPU tests only; `ttp push` alone.
- Build facts: `/home/smarton/fasth3/data/builds/1544d8031e07` is empty. CPU tests ran against
  `/home/smarton/fasth3/data/builds/38050129ed12`; the device kit uses task 1519's build
  `/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1140-land`.
- Next: stack rebuilt on the tip as C0, A, B, P, S, X (no gate test), notes and kit commits on top; HEAD.sha = X;
  rerun `fasth3-cpu bash tt-project/t1520/prep1520.sh`; push C0 alone (land branch at C0); `fasth3-box-health blx04`;
  launch `ttp detach chain1520 --step none --idle-ok "waits on the blx04 broker" -- bash <worktree>/tt-project/t1520/chain1520.sh`;
  hand off waiting on `tt-project/t1520/chain1520.done`. Then rows: `rows1520.py rows NAME W H PICTURE ON.yuv OFF.yuv OUT.json`
  per shape and seed (clips `/home/smarton/fasth3/data/t1520/out/v1t-<token>.yuv`), sheet + video1520.sh, look, then
  land each passing shape (branch at its commit), `landed:` note, note to sulphur.
- 11:50 EST: stack rebuilt on ltx-rt tip bb3645e89ac9 (the old shas above are superseded; backup branch `t1520-old`):
  C0 f2edeb8e48a6 (cleanup the coordinator ordered at 11:13 EST; 3 files, +7 -20) <- A' 2996a9cc0c2f (5 s 1344x768)
  <- B' efafebb710b7 (15 s 1344x768) <- P' 5c671da4a344 (768x1344 4/5/6/8 s) <- S' 0d2c591fb8a3 (768x768 4/8/10/15 s)
  <- X' 62f80d88bdf5 (1344x768 4/6/8 s); notes and kit commits on top. CPU tests at C0 and X': test_policy 181
  passed, test_decode_order 9 passed; each shape commit's new row fails on its parent.
- Device chain launched 11:41 EST on head X' (`HEAD.sha`), all 14 shapes listed, arms 2o and 2p per seed:
  `ttp detach chain1520` (log and rc in `tt-project/state/runs/5685/chain1520.{log,rc}`; state, results, `jN.ok`
  and `chain1520.done` in `tt-project/t1520/`). j1 = blx04 broker job 170. Nothing rendered was read yet.
- C0 push: land worktree `tt-project/worktrees/t1520-land` (branch `ttp/t1520-land` at C0). `ttp push` wants
  `ttp checks` passed on that commit there first: checks started 11:47 EST detached (`checksC0.log`/`.rc` in the run
  folder). Next for C0: when checks pass, `cd <land worktree> && ttp push --detach`, record the marker, then
  `ttp note "landed: <sha> ..."`.
- Next for the shapes, once `tt-project/t1520/chain1520.done` exists: check `chain1520.results` and for `.error`
  files in `/home/smarton/fasth3/data/t1520/out`; per shape and seed
  `fasth3-cpu python tt-project/t1520/rows1520.py rows NAME W H /home/smarton/fasth3/data/t1520/frames/ex4-first-<W>x<H>.png
  <out>/v1t-ex4s-<sec>-<W>x<H>-f8-2p-s<seed>.yuv <the -2o- twin> /home/smarton/fasth3/private/erosmax-colour/t1520/<NAME>.json`,
  then `rows1520.py sheet` and `video1520.sh`; look at the sheets and difference videos before quoting a number.
  A shape that needs the trims and holds lines 1-4 on three seeds: move `ttp/t1520-land` to its commit (rebased on the
  tip when ltx-rt moved), `ttp checks --target origin/ltx-rt`, `ttp push --detach`, `landed:` note, note to sulphur.
  A commit that bundles lengths with different verdicts is split. A job that was preempted or hung is resubmitted by
  hand (the chain resubmits only on exit 7).
- 11:56 EST (times in the entry above run about 5 min late: the chain started 11:41, the C0 checks 11:43 EST).
  No clip rendered yet. blx04 broker job 170 (j1) was cancelled by the coordinator at 11:44 EST while queued: sulphur
  holds blx04 for users (`blx04-chat.test-hold`, gone by 12:44 EST at the latest). Not a failed arm. The first chain
  recorded it as `rc 1 job 170 killed` and went on to j2 (refused). I stopped that chain and the rows driver by pid,
  moved its `chain1520.state/.results/.done/.log` to `tt-project/t1520/cancelled-170/`, and relaunched both 11:54 EST:
  `ttp detach chain1520b --idle-ok ... -- bash tt-project/t1520/chain1520.sh` (starts at j1; a refused submit is retried
  each minute for 4 h, so it submits nothing while `tt-project/harness/bin/fasth3-blx04-users-first` exits 75) and
  `ttp detach rows1520b --idle-ok ... -- bash tt-project/t1520/rowsall1520.sh` (after each job: rows line, contact
  sheet, then the 2x2 difference videos, on the CPU through fasth3-cpu; ends with `tt-project/t1520/rows1520.done`).
  Logs and rc: `tt-project/state/runs/5685/{chain1520b,rows1520b}.{log,rc}`. If either driver is dead at the wake
  (no pid, rc file present, no `rows1520.done`): relaunch the same two commands; the chain adopts recorded jobs.
- Review of the code stack bb3645e89ac9..62f80d88bdf5 (ponytail lane, opus helper): no finding, verdict ship
  (`ponytail.json` in the run folder names X' 62f80d88bdf5). It could not run the tests; I ran them (above).
- C0 f2edeb8e48a6: `ttp checks --target origin/ltx-rt` passed 11:53 EST (4 checks, on yyz2-d26u02); `ttp push --detach`
  started 11:53 EST from `tt-project/worktrees/t1520-land`, marker
  `/home/smarton/fasth3/tt-metal/tt-project/state/pushes/t1520-20261208-165357-2041577.json`. When
  `ttp push --result <marker> --pushed` says it landed: `ttp note "landed: <sha> ..."` (cleanup, no clip changes).
- Next, when `tt-project/t1520/rows1520.done` exists: read `/home/smarton/fasth3/private/erosmax-colour/t1520/ROWS.txt`
  (39 pairs: j1 6, j2 12, j3 12, j4 9), `MISSING.txt`, `rows.err`, `tt-project/t1520/chain1520.results`, `.error`
  files in `/home/smarton/fasth3/data/t1520/out`; look at each shape's sheet (`<name>.png`) and difference video
  (`<name>.mp4`) before quoting a number; decide per shape by the pass lines; land each passing shape alone (move
  `ttp/t1520-land` to its commit rebased on the ltx-rt tip, `ttp checks --target origin/ltx-rt`, `ttp push --detach`),
  `landed:` note with commit, shape and the two keys, note to sulphur (form: task 1487's `sulphur2.txt`). Drop the
  commit of a shape with no ramp; split a commit whose lengths differ in verdict (S' holds 768x768 4/8/10/15 s; task
  1341 decides whether 4 s stays on the two-pass list). Follow task 1519's verdict on the second trim if it came.

## Run 5806 (12-08, 15:25-15:50 EST): rows read, 5 s on its way to ltx-rt

- Rows of j1-j3 (30 pairs) are in `/home/smarton/fasth3/private/erosmax-colour/t1520/ROWS.txt`; the control
  (`tt-project/t1520/control1520.py DST CLIPS OUT`) in `CONTROL.txt` there: luma planes byte-equal on 30/30 pairs,
  frame 0 with trims on 0.9998-1.0006 of the picture on 30/30 (off 1.038-1.063).
- Verdicts by the pass lines as written:
  - 5 s 1344x768: lines 1-4 pass on seeds 42/43/44 (on 0.990-1.010; off 1.053-1.116). Sheet and difference video
    looked at (s42): off is visibly more saturated than the picture, on matches it. LANDS.
  - 15 s 1344x768: s42 and s43 pass; s44 misses line 1 at the last frame only (on 1.081, off 1.164; the view there
    is a different one). Ramp taken out on 3/3 (frames 0-8 on 0.998-1.002). Miss by the letter: NOT landed.
  - 768x1344 4/5/6/8 s: line 1 misses on 12/12 at frames >= 8 (the camera moves, trims-off itself reads 0.85-1.06).
    The ramp trim's guard left the ramp alone on 12/12 (no rise in frames 0-8); only the constant picture gain
    0.952-0.964 applies. NOT landed.
  - 768x768 4/8/10 s: line 1 misses at later frames; ramp left alone 9/9, picture gain 0.947-0.956 only. NOT landed.
  - 768x768 15 s: line 1 misses at frames 120/last; ramp taken out 3/3 (frames 0-8 on 0.998-1.002). NOT landed.
- 5 s landing: land branch `ttp/t1520-land` at 0ec2c4ce7830 (A' on ltx-rt tip daba1be9758b; CPU tests 190 passed).
  `ttp checks --target origin/ltx-rt` detached as `checks5s` (rc file `tt-project/state/runs/5806/checks5s.rc`):
  waits at blx04's load gate (load 60+), the spill host yyz2-d26u02 route is down. `tt-project/t1520/land5s.sh`
  (detached as `land5s`, rc `tt-project/state/runs/5806/land5s.rc`) waits for that rc, then `ttp push --detach`,
  writes `5s.marker`, `5s.push`, `5s.landed`, sends the `landed:` note (`5s.noted`) and the note to sulphur
  (`sulphur-5s.txt`, `5s.sulphur`). It can be run again by hand: finished steps are skipped.
- j4 (blx04 job 220, 1344x768 4/6/8 s): queued since 15:22 EST. When `tt-project/t1520/rows1520.j4.done` exists: read
  the 9 new rows in ROWS.txt, look at a sheet and a difference video, rerun control1520.py; lengths that pass lines
  1-4 on three seeds land from X' 62f80d88bdf5 (cherry-pick onto the tip after 5 s is in; split by length if the
  verdicts differ), each with its `landed:` note and a note to sulphur (form: `sulphur-5s.txt`).
- Not landed commits stay on this branch: B' efafebb710b7 (15 s), P' 5c671da4a344 (portrait), S' 0d2c591fb8a3
  (square). A follow-up asks for the decision on line 1 for clips whose scene leaves the start picture.

## Second control (15:40 EST): blocks that still show the picture (`still1520.py`, STILL.txt)

`tt-project/t1520/still1520.py DST CLIPS FRAMES OUT` (output `/home/smarton/fasth3/private/erosmax-colour/t1520/STILL.txt`,
30 lines): at each line-1 frame only 16x16 blocks whose luma still shows the picture (mean abs luma difference to
the picture <= its frame-0 value + 2 grey levels; the same blocks for both arms, luma being byte-equal), the sum
of chroma magnitude over the picture's on those blocks, and the share of blocks counted.
- 5 s 1344x768 (share 0.70-0.89): on 0.994-1.013, off 1.053-1.118. Confirms the rows on unmoved content.
- 15 s 1344x768: the colour keeps rising after frame 8 on unmoved blocks. s42 on 1.000/1.006/1.005/1.036/1.064
  (share 1.00/0.55/0.36/0.16/0.08), s43 on 1.000/1.004/1.011/1.019/1.055 (share 1.00/0.89/0.83/0.37/0.23), off
  1.05/1.08-1.09/1.07-1.10/1.09-1.12/1.15. The trims halve it and do not hold line 1: the miss at 15 s is not only
  scene change. A hold that follows the rise past frame 8 is the change to propose (trim logic: not this task).
- 768x1344 (4/5/6/8 s): f8 (share 0.20-0.48) on 0.992-1.013, off 1.029-1.064. f24 (share 0.05-0.23) off 0.93-1.05
  (9 of 12 at or under 1.02), on 0.89-1.01: the clip's own colour is back at the picture's level by frame 24 and the
  constant picture gain (0.952-0.964) then puts it 4-5 % under. The trims as they are do not suit portrait.
- 768x768 4/8/10 s: f8 (share 0.41-0.71) on 1.002-1.016, off 1.049-1.071; f24 (share 0.14-0.38) on 0.999-1.049,
  off 1.054-1.101; later shares <= 0.11 (not readable). The sheet of 10 s s42 shows why: the camera leaves the
  start picture (the sign slides out by f24, a plant wall by the last frame).
- 768x768 15 s: f8 (share 0.84-0.86) on 0.998-0.999, f24 (share 0.53-0.68) on 0.991-0.995 (off 1.055-1.074);
  f120/last shares <= 0.09.
- bgstab `--yplane`: not run. Luma is byte-equal on against off on all 30 pairs, so a luma stability measure is the
  same number for both arms by construction.

## State at 15:50 EST (run 5806, after the 3rd compaction)

- `checks5s` still waits for a checks slot at blx04's load gate; `land5s` waits on it (see above).
- blx04 job 220 (j4) queued; rows driver `rows1520c` (run 5806) waits for it.
- Wait probe: `tt-project/t1520/probe1520b.sh` (exit 0 when `rows1520.j4.done` exists, the rows driver ended, the
  chain ended without its done file, or `land5s.rc` is non-zero).
- Next step on wake: `cat tt-project/t1520/5s.landed` (5 s commit on ltx-rt; else read `land5s.log` and rerun
  `tt-project/t1520/land5s.sh`); read ROWS.txt lines 31-39 (j4), a sheet and a difference video, rerun
  control1520.py and still1520.py; land the lengths of X' 62f80d88bdf5 that pass; then the final hand-off with the
  chat message (per shape: needed, rows, commit or why none).

## State at 16:00 EST (run 5806, hand-off `waiting`)

- 5 s: `ttp checks` passed on 0ec2c4ce7830 at 15:52 EST (4 checks). `land5s` started `ttp push --detach` (marker in
  `tt-project/t1520/5s.marker`, log `tt-project/state/pushes/t1520-20261208-204933-1385105.log`): it holds the push
  priority slot and waits at blx04's load gate (load 47-99, others' work). The spill host yyz2-d26u02 is down (bridge
  forward 127.0.0.1:2254 refused; `fasth3-checks-spill-pre yyz2-d26u02` rc 75), so the push is left where it is.
  When it lands, the helper writes `5s.landed` and sends both notes (`5s.noted`, `5s.sulphur`).
- 4/6/8 s 1344x768: land branch `ttp/t1520-landx` (worktree `tt-project/worktrees/t1520-landx`) at b091373426bb = the
  three entries on top of 0ec2c4ce7830; `test_policy_minimax_h3.py` 181 passed. (The pre-commit hook
  check-models-do-not-import-tests fails on the ltx-rt tip for `models/tt_dit/tools/diffvae_bench.py:756`, a file this
  task does not touch: committed with `SKIP=check-models-do-not-import-tests`, every other hook ran.)
  `tt-project/t1520/landx.sh` lands it (waits for `5s.landed`, rebase, `ttp checks`, `ttp push`, both notes); it needs
  `tt-project/t1520/sulphur-x.txt` (with @SHA@, form `sulphur-5s.txt`) written from the j4 rows. If a length misses a
  line, amend the branch to the lengths that pass (and the subject, also `SUBJ` in landx.sh) before starting it.
- On wake (probe `tt-project/t1520/probe1520b.sh` passes): 1) `cat tt-project/t1520/5s.landed`; 2) `sed -n 31,39p`
  of ROWS.txt, a sheet (`ex4s-6-1344x768-s42.png`) and a difference video; 3) rerun control1520.py and still1520.py
  (through the absolute `fasth3-cpu`); 4) if the rows pass: write sulphur-x.txt, `ttp detach landx --idle-ok "waits on
  the push queue" -- tt-project/t1520/landx.sh`; 5) final hand-off: fill `tt-project/t1520/MESSAGE-draft.md`
  (`rowstable.sh` prints the rows block) into result.json `message`, with `cells`, `no_push` and the three follow-ups.

## State at 16:00 EST, run 5806 hand-off (waiting)
- blx04 job 220 (j4: 1344x768 at 4, 6 and 8 s) runs; rows driver `rows1520c` writes ROWS.txt lines 31-39 and `tt-project/t1520/rows1520.j4.done`.
- 5 s push in flight by `land5s` (marker in `tt-project/t1520/5s.marker`); it sends both notes by itself.
- `tt-project/t1520/sulphur-x.draft.txt`: text for the 4/6/8 s note; fill @JOB@, @ROWS@ (rowstable.sh lines of the three lengths), @LUMA@ (the luma and flicker line from CONTROL.txt), keep @SHA@, save as `sulphur-x.txt` (under 4000 chars), then start `landx` (see "State at 16:00 EST" above).
- result.json of this run: waiting on `tt-project/t1520/probe1520b.sh`.

## Run 5819 (12-08, 16:00-16:20 EST): 4, 6 and 8 s read, landings behind a gated helper
- Job 4 (blx04 job 220, head 62f80d88bdf5) rows read: 1344x768 at 4, 6 and 8 s need the trims (off 1.050-1.124) and
  pass lines 1-4 on seeds 42/43/44 (on 0.996-1.011). ROWS.txt lines 31-39. Controls rerun over all 39 pairs: luma
  byte-equal 39 of 39 (CONTROL.txt); blocks that still show the picture on 0.996-1.014 against off 1.050-1.128
  (STILL.txt). Chroma flicker over all 39 pairs 0.90-0.96 of the twin. Sheet and difference video of 6 s seed 42
  looked at: trims off visibly more saturated at frame 0, trims on matches the picture.
- Verdicts stand: 5 s pass; 4, 6, 8 s pass; 15 s 1344x768 miss (seed 44 last frame 1.081); portrait 12 of 12 miss;
  square 12 of 12 miss. Every shape needed the trims.
- 16:07 EST: the 5 s push of run 5806 (marker t1520-20261208-204933-1385105) had waited 17 min at blx04's load gate
  with the spill host yyz2-d26u02 down (ssh rc 255) and held the push turn for every task: stopped with
  `ttp push --stop` (the spec's rule), old helper stopped with `ttp detach --stop land5s`. Old marker and push output
  kept as `5s.marker.stopped1`, `5s.pushout.stopped1`.
- New helper `tt-project/t1520/landall.sh`, detached as `landall` (log and rc in tt-project/state/runs/5819/):
  waits until the spill host answers and `fasth3-checks-spill-pre yyz2-d26u02` passes (or blx04's load is under 20),
  then per land branch: rebase on origin/ltx-rt, `ttp push --detach`, stop and re-gate a push that sits at the load
  gate 200 s, on a landing the `landed:` note and the note to sulphur. Order: 5 s (worktree t1520-land, branch
  ttp/t1520-land, one commit), then 4/6/8 s (t1520-landx, ttp/t1520-landx, one commit on top of 5 s after its rebase).
  State files in tt-project/t1520/: `5s.landed`, `x.landed` (shas), `5s.noted`, `x.noted`, `5s.sulphur`, `x.sulphur`,
  `*.pushout`, `*.push`, `*.stops`. Exit: 0 both landed and noted; 2 a push did not pass (read `*.push`, `*.pushout`);
  3 a land branch is not the one expected commit; 4 gave up after 8 h at the gate; 5 a note text is missing.
- Next step (a light wake can do it): when landall.rc is 0, `tt-project/t1520/final1520.py > "$TTP_RUN_DIR/result.json"`
  (the done hand-off with the chat message, cells and three follow-ups), then
  `ttp obligation receipt o569 "<the two shas, ROWS.txt>"` and `tt-project/harness/bin/tp-commit --check`.
  When landall.rc is not 0: read landall.log and the push files, fix at standard tier (rerun `landall.sh` detached;
  it skips what has landed).

## Run 5862 (12-08, 18:05-18:20 EST): why landall ended rc=2, the fix, the wait

- Woken by "detached job failed: landall rc=2" (run 5819's helper, 18:06 EST). Cause: the helper rebased the 5 s
  land branch onto the ltx-rt tip (new head f1871db08677), and `ttp push` lands only a head that `ttp checks`
  passed on in that worktree (`5s.pushout` has the refusal). Nothing was pushed, nothing lost.
- Fix: `landall.sh` runs `ttp checks --target origin/ltx-rt` on the rebased head before `ttp push --detach`.
- Spill host yyz2-d26u02 is banned for every project since about 18:00 EST (the account's
  `checks.no_spill_hosts`; `ttp checks --host yyz2-d26u02` is refused, `ttp checks --slot-status` lists the ban).
  So checks and the push's own tests run only on blx04, parked at its load gate (load 33-48 on 32 cores from
  others' work) with their place kept (this task's run is first in the parked queue, `[owed, p-1]`). The helper
  no longer waits for the spill host before it starts; it starts a parked run again (at most 3 times) only when
  the spill host can take it (`spill_ok`: answers, pre-run hook passes, not banned). Stopping a parked run with
  no spill host to go to would only lose its place. The load limit is not touched.
- Helper now: `ttp detach landall3` of run 5862, log and rc in `tt-project/state/runs/5862/landall3.{log,rc}`
  (landall and landall2 of this run are the two stopped tries); checks output in `tt-project/t1520/5s.checks`
  and `x.checks`; 8 h limit (rc 4).
- `tt-project/t1520/finish1520.sh` is the wait's `on_pass_cmd`: with landall3 rc 0 it writes the final hand-off
  (`final1520.py`) to `$TTP_RESULT` and files the o569 receipt (`receipt.done`); else it exits non-zero and the
  task wakes.
- Next step when woken: `cat tt-project/state/runs/5862/landall3.rc`. 0 and no final hand-off yet:
  `tt-project/t1520/final1520.py > "$TTP_RUN_DIR/result.json"`, the receipt (see finish1520.sh),
  `tt-project/harness/bin/tp-commit --check`. Not 0: read `landall3.log`, `<prefix>.checks`, `<prefix>.push`,
  `<prefix>.pushout`; fix; rerun `landall.sh` detached under a new name and point finish1520.sh's `LANDALL_RC`
  default at its rc file (it skips what has landed).

## Run 5893 (12-08 19:27-19:40 EST): both landings settled, final hand-off

- Woken because `landall3` ended rc=0. Read on origin/ltx-rt: `f1871db08677` (5 s 1344x768) and tip
  `84df873aec96` (4, 6, 8 s 1344x768), each policy.py and its test only. `landed:` notes are in
  (`5s.noted`, `x.noted`).
- Notes to sulphur: 5 s note 085218be946a0af6 delivered and read; 4/6/8 s note 125c6d44ca4e0df3 queued
  in this project's outbox (limit of 10 notes an hour), the daemon files it.
- 13:03 EST update (bgstab `--yplane`): run on the 12 landed pairs from the raw I420 frames
  (`BGSTAB-yplane.jsonl`, `BGSTAB-yplane2.jsonl` beside ROWS.txt; pair lists `bgstab-yplane*.pairs`).
  Trims on and trims off give the same row on 12 of 12 (ratio_mean 1.0, mask_iou 1.0): gap 0. No device job.
- 19:00 EST update: the HiFi4 block folded from #1546 is not this task's; no work done on it.
- o569 milestone receipt filed (`receipt.out`, `receipt.done`); the call is
  `ttp obligation --milestone t1520 receipt o569 "<evidence>"` (options before `receipt`; the form in
  finish1520.sh had them after and failed with a usage error, now fixed there).
- Final hand-off: `tt-project/t1520/final1520.py > $TTP_RUN_DIR/result.json` (status done, outcome landed,
  no_push: both code commits reached ltx-rt through this task's own `ttp push` from land branches).
- Nothing is left for this task. Open work is in the three follow-ups of the hand-off (15 s hold past
  frame 8; the decision on line 1 for scenes that leave the picture; portrait).

## Run 5893, after the notes-paths send-back (00:45 EST 12-09)

- The hand-off check `fasth3-notes-paths-check` refused the hand-off: the task head listed the three unlanded shapes
  (15 s 1344x768, portrait, square: 9 list entries + 9 test rows that no pushed commit holds).
- Fix: commit 11e25b693b6f takes those entries off the head; the trims list and its test equal ltx-rt's (84df873aec96).
  `test_policy_minimax_h3.py` 181 passed against build `/home/smarton/fasth3/data/builds/38050129ed12`.
  The commits efafebb710b7, 5c671da4a344 and 0d2c591fb8a3 stay in the branch history; their patches are in
  `tt-project/t1520/unlanded/` (`git am` or `git apply` one onto an ltx-rt head to get the entries back).
- The check passes on the new head (rc 0). Final hand-off: `tt-project/t1520/final1520.py > "$TTP_RUN_DIR/result.json"`.
