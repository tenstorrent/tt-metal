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
