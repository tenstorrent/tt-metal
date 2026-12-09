# Task 1633 notes (Flash linear pins: balanced AGMM pins, fused ff2 pin)

Base: ltx-rt tip e6b750851e27. Build key a29b7b89691c (staged on yyz2-d30u08 as build-a29b7b89691c).
Chain state and fetched clips: /home/smarton/fasth3/data/t1633 (untracked).

## Done (06:05 EST 12-09)
- Read the pin code. On the bucketed path (Flash, MINIMAX_H3_DYNAMIC_LENGTH=0), 9216 rows a device (text rung 73,728):
  - accurate (the tip's default): to_qkv table block (4, 6, 16), ff1 (4, 3, 16), to_out (6, 8, 8), fp32 dest acc on.
  - balanced (MINIMAX_H3_AGMM_MODE=balanced): to_qkv class pin M8 K7 N12, ff1 class pin M8 K6 N16, both subblock 4x2,
    grid 12x9, 6 workers a link, transposed grid, fp32 dest acc OFF; to_out unchanged.
  Checked on CPU with /tmp/t1633-pins-check.py against build a29b7b89691c.
- ff2 (plan row 5): Flash's ff2 already runs the fused matmul + reduce-scatter op (linear.py:821,
  get_fused_mmrs_config); the v2.3 rule pick at M 9216 / 9728, K 3584, N 5376 is 12x8, M6 K4 N8, subblock 2x2, the
  same as _PINNED_BLOCKINGS of mmrs_config.py. The "fused ff2 pin" equals what the tip runs: 0 s. A swept blocking
  could give at most about 5% of 95-100 ms = 5 ms a forward = 0.03 s a clip, under the 0.1 s landing line. No code
  change, no A/B; the step-1 job logs `T1633 pins mmrs ff2 ...` as the device proof.
- tt-project/t1633/drive_flash1633.py: task 1620's driver plus the pin logger (T1633 pins lines, `pins` in records).

## Next
1. Adapt job1633.sh / chain1633.sh to yyz2-d30u08 (own folder $T/t1633), stage tree-e6b750851e27, write the rule
   file, launch `ttp detach chain1633 ... chain1633.sh a` (text, base 230 s + balanced 340 s in one locked job).
2. FIRST note from sec1633.py + fasth3_ab.py table.
3. If balanced saves 0.1 s or more: stage e (first + last), picture rows, ROWS note, landing.

## State at 06:10 EST 2026-12-09 (run 6208, after the 4th compaction)
Done since the first notes:
- job1633.sh adapted to the lane yyz2-d30u08 (folder /mnt/raid/smarton/fasth3-d30u08, build-a29b7b89691c, tree-e6b750851e27;
  the job script and driver live in $T/t1633/ on the box; `T1633 pins` lines in its tail). bash -n ok.
- Rule file written before any job: /home/smarton/fasth3/private/flash/RULE-add-1633.txt (read-only, sha256 d85437d9db4b...,
  .sha256 beside it). Never rewrite it.
- ff2 pin: the bucketed path already runs the v2.3 rule pick 12x8 M6 K4 N8 sb 2x2 = the pinned blocking of mmrs_config.py:
  0 s by identity; no code change, no A/B. The stage-a job's `T1633 pins mmrs` line is the device proof.
- Lane probe 06:12 EST: d30u08 1 waiting (behind task 1631), c21u08 3 waiting -> d30u08.
Design of the chain (chain1633.sh a e):
- stage a (text): one locked job = base 230 s (label fl1633a0, no env file) + balanced 340 s (label fl1633a, tasks/t1633-bal.env
  = MINIMAX_H3_AGMM_MODE=balanced); plan wmos-n243-f6-t-s44,mos-n243-f6-t-s44,-s42,-s43. Then gate1633.py -> $D/GATE-a.txt
  ("GATE pass" when base - arm >= 0.10 s of mean call_s over the three timed clips), post a.
- stage e (first + last, plan wex4s-n243-f6-e-s44,ex4s...-s44,-s42,-s43, labels fl1633e0 / fl1633e) only on GATE pass; post e.
- State: /home/smarton/fasth3/data/t1633 (untracked).
Next step (exact): finish chain1633.sh/gate1633.py/fetch1633.sh/post1633.sh, stage tree-e6b750851e27 + $T/t1633 + tasks/t1633-bal.env
on yyz2-d30u08 (change ledger entries), `ttp detach chain1633 --idle-ok "waits on the yyz2-d30u08 lock and jobs" --
tt-project/t1633/chain1633.sh a e`, then the FIRST: note from $D/post/SEC-a.txt and $D/GATE-a.txt.

## 06:14 EST: chain launched
- `ttp detach chain1633 --idle-ok ... -- tt-project/t1633/chain1633.sh a e`, pid 3902330, log and rc in
  tt-project/state/runs/6208/chain1633.{log,rc}; retry_when: `ttp detach --check .../state/runs/6208/chain1633.rc`.
- Box: yyz2-d30u08 (Quad's job held it since 06:08 EST, 0 waiting; c21u08 had 1 waiting behind task 1630). Staged there:
  t1633/{job1633.sh,drive_flash1633.py}, tasks/t1633-bal.env; tree-e6b750851e27 was already there (tt_dit .py hash equal
  to the commit). Change ledger #8560 (undo: rm of those and of out/fl1633{a0,a,e0,e}).
- Files to read when it ends: /home/smarton/fasth3/data/t1633/GATE-a.txt (seconds gate), post/SEC-a.txt, post/RECON-a.txt,
  chain/*.log (the `T1633 pins` lines per arm), STAGE-a.done, STAGE-e.done, POST-a.done, POST-e.done.
- Left: qual1633.sh for the text cell (tx10 lines of the rule file) and its labels; then touch tt-project/t1633/QUAL-READY
  or run `T1633_CASE=<case> bash qual1633.sh <arm label> <base label>` by hand through fasth3-cpu.

## 06:40 EST: stage a done (gate passed), stage e running, picture rows detached

- Stage a (10 s text, job a1-111331 on yyz2-d30u08, both arms in one job): base 13.846 s a clip (forward
  2030.3 ms, load1 4.3-4.4), balanced 13.492 s (forward 1973.3 ms, load1 8.2-10.2): saved 0.353 s a clip,
  57.0 ms a forward. Per seed -0.324 / -0.319 / -0.417 s; decode equal (1.38-1.39 s). `FIRST:` note posted.
  Files: /home/smarton/fasth3/data/t1633/GATE-a.txt, post/SEC-a.txt, post/RECON-a.json (RECON-a.txt is empty:
  fasth3-reconcile printed nothing; do the per-step sum by hand from RECON-a.json).
- Pins in the logs: base to_qkv (4,6,16), ff1 (4,3,16), to_out (6,8,8), fp32 acc on; balanced to_qkv class pin
  M8 K7 N12 and ff1 class pin M8 K6 N16 on 12x9 with fp32 acc off (rows9216 only; the rows5120 lines stay on the
  table blocks). ff2 fused op in both arms: 12x8, M6 K4 N8, subblock 2x2, 5 workers a link = the pinned blocking:
  the fused ff2 pin is what the tip runs, 0 s by identity, no arm.
- Stage e (first + last, job e1-112107) was sent at 06:21 EST; base process ended rc 0 at 06:34 EST, arm running.
  Check in GATE-e (post/GATE-e.txt) whether the balanced class pins also apply at rows9728 (first + last rung).
- qual1633.sh now handles both cells (`T1633_CASE`), helpers flicker1633.py and pulse1633.py (subagent; tx10
  tested on 1617 clips, fl10 on one seed of 1620). tx10 pulse row: whole-frame measure (pulse1432 finds no still
  pixels on scene mo), the still amp posted beside it: say so with the table.
- Detached `qualall1633` (06:39 EST; log and rc in state/runs/6208/): tx10 rows, waits for POST-e.done, fl10
  rows, then `fasth3-score --list post/vb.list` for a cell whose table says "no line of this table ends the arm".
  Tables: post/QUAL-fl1633a-vs-fl1633a0.txt, post/QUAL-fl1633e-vs-fl1633e0.txt; pairs under post/<a>-vs-<b>/.

Next step (next run): `ttp detach --check` on chain1633.rc and qualall1633.rc; read GATE-e, SEC-e, both QUAL
tables (last 25 lines each), look at the pairs (line 9, by eye, a few frames via look1633.py), VBench logs in
post/vb/. `ROWS` note. If every line holds on both cells: code change (Flash defaults to the balanced pins, off
key MINIMAX_H3_AGMM_MODE=accurate), a CPU test that fails on the base, -land branch from origin/ltx-rt, ponytail
review, `ttp checks --target origin/ltx-rt`, `ttp push --detach`, `landed:` note, fasth3-gap-row, note to
sulphur. Else: table and pairs in the hand-off, split arms (to_qkv alone / ff1 alone) as a follow-up. Then
FLASH-BEYOND.txt rows 3 and 5, ledger #8560, `ttp obligation receipt o569`, result.json with `message`.

## 06:43 EST: stage e seconds (post/GATE-e.txt)

First + last 10 s (job e1-112107, both arms in one job): base 15.388 s (forward 2245.0 ms, load1 7.1-8.5),
balanced 14.911 s (forward 2165.0 ms, load1 5.3-6.1): saved 0.477 s a clip, 80.0 ms a forward. The balanced class
pins apply at rows9728 too (to_qkv and ff1 class_pin true, fp32 acc off); ff2 fused blocking equal in both arms.
Device work of this task is over unless split arms are needed; hand-off `waiting` on chain1633.rc and
qualall1633.rc (state/runs/6208).

## 07:20 EST (run 6239): arm BAL judged, split arm BALF started
- ROWS note posted about 07:08 EST. Arm BAL (MINIMAX_H3_AGMM_MODE=balanced): saves 0.353 s a 10 s text clip (13.846 ->
  13.492 s, loads 4.3-4.4 / 8.2-10.2, job a1-111331) and 0.477 s first+last (15.388 -> 14.911 s, job e1-112107).
  Picture: fl10 holds every line and VBench; tx10 misses lines 1 (flicker, seeds 42 and 43), 2 (pulse, all three) and
  6 (luma, 44 and 42): ARM ENDED, no landing. Tables $D/post/QUAL-fl1633a-vs-fl1633a0.txt and QUAL-fl1633e-vs-fl1633e0.txt,
  pairs $D/post/fl1633{a,e}-vs-fl1633{a,e}0/look/*-s{44,42,43}-pair.mp4. In tx10 the arm is another clip (latent PCC
  0.83-0.92), so the strict lines compare different content: named as a context gap, rule not loosened.
- ff2 fused pin: 0 s by identity (both arms already run 12x8, M6 K4 N8, 2x2, 5 workers a link). No arm.
- Base against task 1588's tip row (14.15 s): 0.30 s lower (forwards -0.18, decode -0.02, rest -0.12: this driver
  reuses the prompt encode across seeds).
- Split arm BALF = balanced blockings with fp32 dest accumulation ON, by keys only (tasks/t1633-balf.env):
  MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_AGMM_PIN_5376_5376=8,7,12,2,2 MINIMAX_H3_AGMM_PIN_5376_7168=8,6,16,2,2.
  Rule addendum /home/smarton/fasth3/private/flash/RULE-add-1633b.txt (07:11 EST, read-only, sha256 376358742fe0...),
  written before any BALF clip. Valid only if the arm's log shows these blockings with fp32_dest_acc_en True.
- Box: yyz2-c21u08 (d30u08 held by Quad; c21u08 by task 1634, 0 waiting). Staged there: t1633/{job1633.sh,
  drive_flash1633.py}, tasks/t1633-balf.env; ledger #8577 (undo: rm of those and out/fl1633{b0,b,f0,f}). Ledger #8560
  (d30u08) still open. Host load on c21u08 was 26 (another FastH3 task's CPU job): both arms share it; say so.
- Detached 07:17 EST: `ttp detach chain1633b ... env T1633_BOX=yyz2-c21u08 chain1633.sh b f` (stage b text, labels
  fl1633b0/fl1633b; gate b; stage f first+last only if GATE-b passes, labels fl1633f0/fl1633f) and
  `ttp detach --step none qual1633bf ... env T1633_CHAIN_RC=<run>/chain1633b.rc T1633_WAIT_N=540 bash qualall1633.sh b f`
  (picture rows per cell after its post step, VBench for a cell with no ending line). rc files:
  tt-project/state/runs/6239/{chain1633b,qual1633bf}.rc (qualall1633b.rc = 126 is a dead first try, ignore).
- Read when they end: $D/GATE-b.txt, $D/post/SEC-{b,f}.txt, RECON-{b,f}.json, $D/post/QUAL-fl1633b-vs-fl1633b0.txt,
  QUAL-fl1633f-vs-fl1633f0.txt, $D/post/vb-bf.out and vb/; the arm's pin lines in the job log on the box
  (/mnt/raid/smarton/fasth3-c21u08/out/fl1633b/*.log) or $D/chain/b1-*.log.
- If BALF saves >= 0.10 s and holds every line on both cells: land it as Flash's default on the bucketed path
  (design below), CPU test by exact id, opus ponytail review, `ttp checks --target origin/ltx-rt`, -land branch off
  origin/ltx-rt, `ttp push`, landed: note, bin/fasth3-gap-row, note to sulphur. Else: table and pairs in the hand-off;
  possible further arms by key: QF (to_qkv fp32 off 8,7,12,4,2 + ff1 fp32 on) and FQ (the reverse).
- Landing design: agmm_config.py gets a third mode (bucketed path only: BALANCED's M8 blockings on the transposed grid
  with subblock 2x2 and fp32 on; on the dynamic path it falls to ACCURATE like any bucketed pin); the Flash pipeline
  (pipeline_minimax_h3_flash.py) takes it when neither the kwarg nor MINIMAX_H3_AGMM_MODE is set; off key
  MINIMAX_H3_AGMM_MODE=accurate. Other checkpoints keep their defaults (their picture rows were not run here).

## Run 6252 (12-09 from 07:38 EST): landing the first + last cell

Order (update of 07:38 EST): land the balanced pins for the Flash 10 s first + last request alone (15.388 -> 14.911 s
a call, picture held on seeds 44/42/43, bg ratio 1.065); text keeps today's pins; BALF goes on for text on its own.

- Land worktree: `/home/smarton/fasth3/data/t1633/land`, branch `ttp/t1633-flash-linear-pins-balanced-matmul-pins-a-land`,
  off origin/ltx-rt e6b750851e27. Code commits only there.
- Design: `agmm_pins(..., balanced_rows=())` returns BALANCED's bucketed pin keyed by rows on the bucketed path when the
  mode has none; `agmm_kwargs` looks the rows' pin up first, else the class pin, else the table. ff1's compute config goes
  per call (`ff1_compute_kernel_config` kwarg of ParallelFeedForward.forward / forward_fused_addcmul; `_ff1_kwargs`
  renames the key) because the BALANCED pin has fp32 off. `agmm_balanced_rows` threads pipeline -> transformer -> block
  -> attention. Flash: `FLASH_BALANCED_RUNGS = {("t2va", 4, 8): (77824,)}`, rows empty when a mode is asked.
  Off value: `MINIMAX_H3_AGMM_MODE=accurate` at load.
- Proof hashes (frames): first + last s44 measured arm 1130b80fcce284ad (base 2d24fdb520f8f854); text s44 base
  c126f1c4565da800.
- Canvas scope: rung 77824 also serves first + last at 1536x672 and 768x1344 (same token count). Open: render s44
  on/off pairs of each in the proof job, or say they are included unmeasured.
- State at 07:53 EST: agmm_config.py `agmm_pins` edited (uncommitted) in the land worktree; the rest not yet.
- Next: finish the edit + one CPU test (fails on base), commit, stage the head on the freer lane, detached proof job
  (<= 600 s), ponytail, checks, `ttp push --detach`, landed note, note to sulphur. BALF chain: rc files
  `tt-project/state/runs/6239/{chain1633b,qual1633bf}.rc` not written yet at 07:53 EST.

### Run 6252, state at 07:59 EST 12-09 (4th compaction)
- Land worktree `/home/smarton/fasth3/data/t1633/land` (branch `...-land` off e6b750851e27): 7 source files edited,
  uncommitted (agmm_config, feedforward, block, attention, transformer, pipeline, pipeline_flash).
- Open in code: `by_rows = False` before `if dynamic_length:` in `agmm_pins`; the one new test in
  `models/tt_dit/tests/models/minimax_h3/test_flash_minimax_h3.py` (`_one_block_transformer` gets `balanced_rows=()`).
- Then: CPU tests through `ttp clip --`, fail-on-base proof, commit, stage tree on the freer lane, detached proof job
  (first + last s44 frames 1130b80fcce284ad with no mode env; text s44 frames c126f1c4565da800), ponytail, checks, push.
- Off value: `MINIMAX_H3_AGMM_MODE=accurate` at load. Canvas scope (1536x672, 768x1344 first + last) still open.

## Run 6252, state at the 5th compaction (08:07 EST 12-09)

Done:
- Land commit 4b4bad81c4ce on `ttp/t1633-flash-linear-pins-balanced-matmul-pins-a-land` (worktree
  /home/smarton/fasth3/data/t1633/land, off origin/ltx-rt e6b750851e27), +93/-23 in 8 files. Flash's 10 s
  first + last rung (77824, 9728 rows a device) takes the BALANCED all-gather matmul pins for to_qkv and ff1 when
  no mode is asked; text keeps today's pins. Off value: `MINIMAX_H3_AGMM_MODE=accurate` at load (or the
  `agmm_mode` argument).
- CPU tests: `/home/smarton/fasth3/data/t1633/cpu-tests.sh <worktree> <pytest args>` (build a29b7b89691c);
  test_flash_minimax_h3.py + tests/unit/test_minimax_h3_agmm_pins.py + test_minimax_h3_mm_fidelity.py: 84 passed.
- Commit in the land worktree with `SKIP=check-models-do-not-import-tests` (that hook fails on ltx-rt itself,
  models/tt_dit/tools/diffvae_bench.py:756, not ours).
- BALF chain (text cell split arm) ended rc 0 at 07:54 EST: results in $D/post/SEC-{b,f}.txt, QUAL files, vb-bf.out
  (not read yet).

Next, in order:
1. Fail-on-base proof of the new test (worktree of e6b750851e27 + the new test file) for `self_check`.
2. `ttp slop --diff origin/ltx-rt..HEAD`, opus ponytail review -> $TTP_RUN_DIR/ponytail.json.
3. Stage tree-4b4bad81c4ce by hand on a lane (stage1593.sh refuses our head by its build key):
   `git archive 4b4bad81c4ce models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x`, COMMIT file,
   rsync to <lane folder>/tree-4b4bad81c4ce, tasks/t1633-land.env (`T1593_TREE=tree-4b4bad81c4ce`) and
   tasks/t1633-landoff.env (+ `MINIMAX_H3_AGMM_MODE=accurate`), ledger entry.
4. Proof job (<= 600 s, detached, under the lane's lock): plan
   `wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,wmos-n243-f6-t-s44,mos-n243-f6-t-s44` must give frames
   1130b80fcce284ad (first + last) and c126f1c4565da800 (text); with the off value first + last gives 2d24fdb520f8f854.
5. Canvas scope (1536x672, 768x1344 first + last share rung 77824): pairs or a stated limit.
6. `ttp checks --target origin/ltx-rt`, `ttp push --detach`, `landed:` note, gap row, note to sulphur.
7. Read the BALF results; land or table. FLASH-BEYOND rows 3 and 5; ledger #8560, #8577; o569; result.json.
Lanes at 08:06 EST: c21u08 held by task 1634 (0 waiting), d30u08 held by Quad 15500 (0 waiting), f201 free.

## Run 6252, state at the hand-off (08:45 EST 12-09, 8 compactions)

Land head: 4b4bad81c4ce on `ttp/t1633-flash-linear-pins-balanced-matmul-pins-a-land` (worktree
`/home/smarton/fasth3/data/t1633/land`, off origin/ltx-rt e6b750851e27, +93/-23, one commit).
- Done on that head: CPU tests 84 passed; new test fails on the base (`1 failed`, AttributeError
  `_balanced_pin_rows`, log `data/t1633/chain/failbase.log`); ponytail pass
  (`state/runs/6252/ponytail.json`); `ttp slop --diff origin/ltx-rt..HEAD`: adds none.
- Off value: `MINIMAX_H3_AGMM_MODE=accurate` at load. Serving reloads the Flash transformer and
  re-warms the 77824 trace; no build.
- Staged on both lanes (ledger #8651 yyz2-d30u08, #8652 yyz2-c21u08): `tree-4b4bad81c4ce`,
  `tasks/t1633-land.env`, `tasks/t1633-landoff.env`.

Proof job (update step 3): detached `proof1633` (run 6252, pid 1760654) took yyz2-c21u08 at
08:41 EST; job log `data/t1633/chain/l91-134135.log`; rc file `state/runs/6252/proof1633.rc`.
Check when it ended with rc 0:
`python3 -I tt-project/t1633/check1633land.py /home/smarton/fasth3/data/t1633/out fl1633l-ex4s-n243-f6-e-s44=1130b80fcce284ad fl1633l-mos-n243-f6-t-s44=c126f1c4565da800 fl1633lo-ex4s-n243-f6-e-s44=2d24fdb520f8f854`
(`PROOF pass` = first + last on equals the measured arm, text equals base, off value equals base).

Open, in order:
1. Read the proof (above). A fail: read the record lines, do not push.
2. Canvases (update step 2): the selection takes 1536x672 and 768x1344 too (same rung 77824).
   rsync the new `tt-project/t1633/drive_flash1633.py` to `<box>:/mnt/raid/smarton/fasth3-<short>/t1633/`
   (box copies are the old driver), then one detached job a canvas:
   `ttp detach canvA --idle-ok "waits on the lane lock" -- tt-project/t1633/proof1633.sh c 285 fl1633c wex4s-n243-f6-e-s44-c1536x672,ex4s-n243-f6-e-s44-c1536x672 t1633-land.env 285 fl1633co wex4s-n243-f6-e-s44-c1536x672,ex4s-n243-f6-e-s44-c1536x672 t1633-landoff.env`
   (tag letter d for 768x1344 with labels fl1633d / fl1633do; proof1633.sh's own fetch uses the
   default seeds, so fetch again: `T1633_BOX=<box> T1633_SEEDS=44 T1633_CANVAS=c1536x672 bash fetch1633.sh fl1633c fl1633c`
   and the same for fl1633co), then `T1633_CANVAS=c1536x672 bash qual1633.sh fl1633c fl1633co`
   -> `data/t1633/post/QUAL-fl1633c-vs-fl1633co-c1536x672.txt`. A canvas is in only if no rule line
   misses; a canvas that misses or does not render: limit the selection (new head, new ponytail,
   new proof) or leave it out by a follow-up. Untested: whether the pipeline renders these canvases.
3. `ttp checks --target origin/ltx-rt --detach` in the land worktree, then `ttp push --detach`,
   `ttp note "landed: ..."`, `bin/fasth3-gap-row`, `ttp note --to sulphur ...`.
4. FLASH-BEYOND.txt rows 3 and 5; close ledger #8560, #8577, #8651, #8652 after the undo.

Split arm BALF (yyz2-c21u08, loads 35-42): text 13.917 -> 13.665 s (0.252 s), first + last
15.312 -> 15.081 s (0.230 s). Lands on neither cell: text misses line 2 pulse and line 6 luma on
seeds 44, 42, 43; first + last misses line 2 on seeds 44 and 42. Pairs `fl1633b-*` / `fl1633b0-*`
and `fl1633f-*` / `fl1633f0-*` under `data/t1633/out/`.

### 08:47 EST: canvas chain started detached (run 6252)

`ttp detach canvas1633 -- tt-project/t1633/afterproof1633.sh <proof1633.rc>`: waits for the proof job, writes
`data/t1633/post/PROOF-land.txt` (hash check), and on `PROOF pass` runs `canvaschain1633.sh`: driver rsync to both
lanes, then a job a canvas (tag c: 1536x672, labels fl1633c / fl1633co; tag d: 768x1344, labels fl1633d / fl1633do),
the fetch and `qual1633.sh` -> `data/t1633/post/QUAL-fl1633c-vs-fl1633co-c1536x672.txt`,
`QUAL-fl1633d-vs-fl1633do-c768x1344.txt`. Logs: `state/runs/6252/canvas1633.log`, `data/t1633/chain/{c,d}<try>-*.log`,
`canvas-fetch-*.log`, `canvas-qual-*.log`. rc file `state/runs/6252/canvas1633.rc`.
Next wake: read PROOF-land.txt and the two QUAL files (per-seed lines; "OPEN (1 of 3 seeds)" is expected), then step 3
of the list above (checks, push, landed note, gap row, sulphur note).

## Run 6293 (2026-12-09, state at the 3rd compaction, about 09:55 EST)

Done in this run:
- Canvas pair 1536x672 seed 44 (job c20-135426): line 1 FLICKER static_leaves 0.146/0.137 MISS, background ratio 1.184
  (limit 1.10) -> that canvas is NOT included. 768x1344: no clip, job d66-142844 failed at device open on yyz2-c21u08
  (`RuntimeError: Query mappings failed on device 0 (0000:01:00.0): No such device`; Quad recovers that box; no job there).
- Decision (step 2 of the 07:38 order): limit the pins to the canvas rendered, 1344x768. Head 4b4bad81c4ce (proof passed
  09:33 EST, data/t1633/post/PROOF-land.txt) is therefore NOT pushed: it would run the pins at 1536x672 and 768x1344 too.
- Land worktree /home/smarton/fasth3/data/t1633/land, head e3dc761aa98c (one commit off origin/ltx-rt e6b750851e27,
  +163/-26, 8 files): first landing + canvas gate (`_balanced_pins_at(rung, canvas)` -> `transformer.set_balanced_rows_pins`,
  flag in block_stack's trace key; FLASH_BALANCED_CANVAS = (768, 1344)). CPU tests: 273 passed (5 files). New test fails on
  base e6b750851e27 with AttributeError `_balanced_pin_rows` (data/t1633/chain/failbase2.log).
- Ponytail on e3dc761aa98c: FAIL. (1) block: warm-up runs only 768x1344 (HxW), so at rung 77824 only the flag-on key is
  compiled; a served first + last at the other two canvases sets the flag off, `state.warm` is True, block_stack captures a
  new key with no prep run -> TT_FATAL "Cannot load new binaries during trace capture" possible. (2) block: dead code
  transformer_block_minimax_h3.py:221-225 (construction-time ff1 config pick, `and not agmm_balanced_rows`): pass
  `self.ff1_compute_kernel_config` and delete. (3) note: low-res `_denoise` passes no canvas (dup trace only with
  MINIMAX_H3_LOWRES_STEPS; Flash never reaches it).
- tree-e3dc761aa98c staged on yyz2-d30u08 and yyz2-c21u08 (env files tasks/t1633-land.env / t1633-landoff.env point at it).
- check1633land.py and proof1633.sh take the head from T1633_HEAD.

Reference frames hashes (seed 44): fl 1344x768 pins 1130b80fcce284ad; text c126f1c4565da800; fl 1344x768 off value
2d24fdb520f8f854; fl 1536x672 pins 2d1b195656e6db6e; fl 1536x672 table (expected on the gated head) 342f5af56f2cd30f.

Exact next step:
1. Fix ponytail (1): in `_denoise`, a request whose trace key (flag) has no captured trace at a warm rung must run
   untraced once (compile) before capture; CPU test of it. Fix (2): delete the dead lines. Re-run the 5 test files,
   recommit as one commit (SKIP=check-models-do-not-import-tests), fresh opus ponytail -> $TTP_RUN_DIR/ponytail.json pass.
2. proof1633.sh: only yyz2-d30u08. Stage the final head (stageland1633.sh yyz2-d30u08 <sha>), ledger entry for the tree.
   Proof (one job <= 600 s): land.env plan `wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,wmos-n243-f6-t-s44,mos-n243-f6-t-s44,
   wex4s-n243-f6-e-s44-c1536x672,ex4s-n243-f6-e-s44-c1536x672` (expect 1130..., c126..., 342f...), then landoff.env plan
   `wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44` (expect 2d24...). blx04 as third lane if d30u08 waits over 30 min.
3. After PROOF pass: ttp checks --target origin/ltx-rt, ttp push from the land worktree, `landed:` note, gap row,
   note to sulphur, ledger undo/close (#8560, #8577, #8651, #8652 + new), ROWS note, FLASH-BEYOND rows 3 and 5, result.json.

### Run 6293, state at the 5th compaction (10:10 EST)

- Land head is now **e6bede01bf41** (land worktree `/home/smarton/fasth3/data/t1633/land`, one commit off
  origin/ltx-rt e6b750851e27, +196/-29, 9 files). It replaces e3dc761aa98c, which ponytail failed with two findings:
  1. a first + last request the canvas gate turns down (1536x672, 768x1344) at a warm rung captured its trace key
     with no compile run. Fix: `_BucketState.warm_table`; such a request releases the denoise traces and runs
     untraced once, as a cold rung does, the next one captures. A low-res stage always sets the flag on.
  2. dead `and not agmm_balanced_rows` at the ff1 construction-time pick: dropped, lines back to origin/ltx-rt.
  New CPU test `test_a_request_the_balanced_pins_gate_turns_down_on_a_warm_rung_runs_untraced_once` in
  `test_trace_release_minimax_h3.py`. 7 test files: 543 passed, 2 skipped (run dir 6293 `out/clip-3.log`).
- 09:55 EST update acked: yyz2-c21u08 usable again (Quad's chip resets at 09:24-09:26 EST killed job d66-142844-1);
  the proof goes to the shorter queue of yyz2-d30u08 and yyz2-c21u08; after the push: serve name file
  `/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt` (backup `.bak-1209g`), `fasth3-serve-stale`, sulphur note, landed note.
- Owed: ledger entry for tree-e3dc761aa98c staged on both lanes (superseded; remove it), and one for tree-e6bede01bf41.
- Next, in order: (1) fresh opus ponytail on e6bede01bf41 -> `$TTP_RUN_DIR/ponytail.json` pass; (2)
  `bash tt-project/t1633/stageland1633.sh <box> e6bede01bf41`; (3) proof, detached:
  `T1633_HEAD=e6bede01bf41 ttp detach proof2 --idle-ok "waits on the lane lock" -- tt-project/t1633/proof1633.sh <tag> 330 fl1633p <plan1> t1633-land.env 200 fl1633po <plan2> t1633-landoff.env`
  with plan1 `wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,wmos-n243-f6-t-s44,mos-n243-f6-t-s44,wex4s-n243-f6-e-s44-c1536x672,ex4s-n243-f6-e-s44-c1536x672`
  and plan2 `wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44`; expected frames hashes: first + last 1344x768 `1130b80fcce284ad`,
  text `c126f1c4565da800`, 1536x672 (table) `342f5af56f2cd30f`, off value `2d24fdb520f8f854`;
  (4) `ttp checks --target origin/ltx-rt --detach` and `ttp push --detach` in the land worktree; (5) the 09:55 landing steps.

### Run 6293, 10:25 EST: final land head a3bcb6465a02, ponytail pass, proof and checks running

- Ponytail failed e6bede01bf41 once more (the ff1 config pick at construction was dead since `_ff1_kwargs` passes the
  config per call). Head **a3bcb6465a02** drops the pick and `test_block_agmm_mode_on_blackhole` asserts on
  `_ff1_kwargs`. +199/-36, 10 files. 7 CPU test files: 543 passed, 2 skipped (run 6293 `out/clip-6.log`).
  Ponytail on a3bcb6465a02: **pass** (`$TTP_RUN_DIR/ponytail.json`; one note left: no test covers the
  `warm_table = True` write, as none covers the `warm = True` write).
- Staged tree-a3bcb6465a02 on yyz2-d30u08 and yyz2-c21u08 (ledger #8708, #8709); tree-e3dc761aa98c removed there.
- Proof job, detached as `proof3` (run 6293: `proof3.log`, `proof3.rc`), takes the first free lane of
  yyz2-c21u08 and yyz2-d30u08 (`T1633_BOXES`); labels fl1633p (land env: first + last 1344x768, text, first + last
  1536x672) and fl1633po (off value). Check when it ends:
  `T1633_HEAD=a3bcb6465a02 python3 -I tt-project/t1633/check1633land.py /home/smarton/fasth3/data/t1633/out fl1633p-ex4s-n243-f6-e-s44=1130b80fcce284ad fl1633p-mos-n243-f6-t-s44=c126f1c4565da800 fl1633p-ex4s-n243-f6-e-s44-c1536x672=342f5af56f2cd30f fl1633po-ex4s-n243-f6-e-s44=2d24fdb520f8f854`
- `ttp checks --target origin/ltx-rt --detach` started in the land worktree at 10:21 EST (run 6293 `checks.out`, `checks.rc`).
- Then: `ttp push --detach` in the land worktree; after it reports S: serve file line 1 (backup `.bak-1209g`),
  `fasth3-serve-stale`, `landed:` note, note to sulphur, `bin/fasth3-gap-row`, FLASH-BEYOND rows 3 and 5,
  ledger undo and close (#8560, #8577, #8651, #8652, #8708, #8709), result.json.

## Run 6293, 10:28 EST: checks passed, the landing chain runs detached (land3)

- `ttp checks --target origin/ltx-rt` on a3bcb6465a02: 4 checks passed (run dir 6293, checks.log). Ponytail pass, 199 added lines.
- proof3 (started 10:14 EST) still waits for a lane (yyz2-c21u08 held shared by ttproject's spilled checks, yyz2-d30u08
  by Quad task 15500). It gives up after 40 min (about 10:54 EST).
- Detached chain `land3` = `tt-project/t1633/land1633.sh` (log `<run 6293>/land3.log`, rc `land3.rc`, state files in
  `/home/smarton/fasth3/data/t1633/land-state/`): waits for proof3 (one more lane round if it got no lane), runs
  check1633land.py into `post/PROOF-land2.txt`, and only on `PROOF pass` does `ttp push --detach` from the land
  worktree, waits for it, moves the serve file (bak-1209g), sends the landed note and the note to sulphur.
  Exit codes: 0 all done (S in land-state/S); 20 proof3 never ended; 21 hash check failed; 22 the proof job failed;
  23 no lane in round 2 (then: blx04 as third lane under the 09:43 EST rules, or f201); 31-34 the push.
  It is safe to run again after a fix: finished steps are skipped.
- No row of fasth3-rows-owners.json names this change, so no `fasth3-gap-row` call; FLASH-BEYOND.txt rows 3 and 5 get
  the result lines instead.

### Left for the next run (after land3 ends)
1. `tail -n 5 <run 6293>/land3.log`; on a failure quote the job log's last 20 lines and first error line
   (`/home/smarton/fasth3/data/t1633/chain/p*-*.log`) before naming a cause.
2. On rc 0: check `git merge-base --is-ancestor $(cat land-state/S) origin/ltx-rt`, read land-state/note-*.out and
   serve-stale.rc.
3. Append the result lines to rows 3 and 5 of /home/smarton/fasth3/private/flash-cuts/FLASH-BEYOND.txt.
4. Ledger: remove the staged trees and env files on both lanes, close #8560, #8577, #8651, #8652, #8708, #8709.
5. `ttp obligation progress o569` and its receipt; `tp-commit --check`; `ttp push --own --detach` for this branch.
6. result.json: `done`, `no_push` (the land branch landed by my own push), `message` from the draft below,
   `self_check` (tests' commands, fail on base in chain/failbase2.log, ponytail's three rounds).

### Draft of the chat answer (fill in S)
Flash linear pins ([task 1633]): one of the two lands, for one request shape.

1. Balanced all-gather matmul pins
- First + last, 10 s at 1344x768: 15.39 -> 14.91 s a call (0.48 s saved, both arms in one job). The picture held
  every line of the rule file on seeds 44, 42 and 43; background ratio 1.065 against the limit 1.10; VBench level.
  Landed on ltx-rt: <commit link S>. Off value: MINIMAX_H3_AGMM_MODE=accurate at load. No rebuild; the 77824 trace
  is captured again at warm-up.
- It is limited to the canvas rendered on three seeds. At 1536x672 (same token count) the seed-44 pair missed the
  flicker line (0.146 against 0.137) and its background ratio was 1.184, so that canvas keeps the table pins.
  768x1344 has no clip (its job failed at device open on yyz2-c21u08 while Quad's test reset the chips: `RuntimeError:
  Query mappings failed on device 0 (0000:01:00.0): No such device`), so it keeps the table pins as well.
- Text, 10 s: 13.85 -> 13.49 s a clip (0.35 s saved; host load 4.3-4.4 on that arm against 8.2-10.2 on the base).
  The picture misses: flicker on seeds 42 and 43, pulse on all three, luma on 44 and 42. Not landed for text.
  Pairs: /home/smarton/fasth3/data/t1633/post/fl1633a-vs-fl1633a0/look/.
- Split arm (the balanced blockings with fp32 accumulation kept on; host load 35-42): text 13.92 -> 13.67 s
  (0.25 s), first + last 15.31 -> 15.08 s (0.23 s); it misses picture lines too and lands on neither.
- Proof on the landed head (one job, both arms): the seed-44 first + last clip equals the measured arm's, the text
  clip equals the base's, the 1536x672 clip equals the table arm's, and the off value gives the clip from before.

2. Fused ff2 matmul + reduce-scatter pin: 0 s. Flash already runs it: both arms log the same ff2 program (12x8
   blocking, M6 K4 N8, 2x2, 5 workers a link), so there is nothing to switch.

Gap: text stays at 13.85 s against Parshwa's 13.54 s (0.31 s left; this landing gives text nothing). The stream
target is 8.0 s; a first + last call is 14.91 s after the landing, 6.91 s left.
Told sulphur: the commit to serve, the key and its off value, and that only this Flash rung changes.

## Run 6316, 10:55 EST: landed, clean-up done

- land3 ended rc 0 at 10:37 EST: PROOF pass on a3bcb6465a02 (post/PROOF-land2.txt: four frames hashes `same`),
  `ttp push` landed S = a3bcb6465a025ac701ceda6d40c081f83eec21f0 (origin/ltx-rt tip, ancestor check rc 0).
- Serve file line 1 is S (backup LTX-RT-SERVE.txt.bak-1209g), fasth3-serve-stale rc 0. `landed:` note sent; note to
  sulphur filed as 3d9a69326d59e7ab.
- FLASH-BEYOND.txt rows 3 and 5 carry their RESULT lines.
- Lanes: this task's files removed from both lane folders (trees 4b4bad81c4ce and a3bcb6465a02, t1633/, env files,
  out/fl1633*); ledger #8560, #8577, #8651, #8652, #8708, #8709 closed. The failed job's log is kept at
  /home/smarton/fasth3/data/t1633/out/fl1633d/run.log. Data folder recorded as ledger #8714 (blx04, ends in 5 days).
- Land worktree /home/smarton/fasth3/data/t1633/land removed (clean, landed); stage/ removed.
- Correction to the draft above: on the text job the base ran at host load 4.3-4.4 and the balanced arm at 8.2-10.2.
- Nothing left for this task.
