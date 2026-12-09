# Task 1488: Flash dense, matmul block-table floor per Flash cell

Base: 297e7379abb5 (Flash land head, task 1456's commits; never edit them). Floor source: 205e5558cda9 +
968d82851319 on branch ttp/t1474-... (never 2038227a9102). No push before
`git cat-file -e origin/ltx-rt:models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py` passes.

## Candidate cells (from 1474: /home/smarton/fasth3/private/flash/timings/GAP-port-1474.txt)

| cell | rung as served (tiles a core) | floor off -> on, s a call | needs a ladder rung | note |
|---|---|---|---|---|
| 10 s first + last | 82688 (27) | 16.45 -> 15.15 | yes: 77824 (26, trapped) | rung alone -0.3 s; other noise length, so another clip than as served |
| 15 s text | 111616 (37, trapped) | 28.08 -> 26.63 | no | same rung and trace as 15 s first keyframe |
| 15 s first keyframe | 111616 (37) | 28.43 -> 27.48 | no | same rung as 15 s text |
| 5 s first keyframe | 41984 (14/17/17, trapped) | 6.28 -> 6.02 | no | |
| 15 s first + last | 120320 (40) | not run, estimate -1.6 | yes: 113664 (37) | D 29.63 |
| 5 s text, 5 s first + last, 10 s text, 10 s first keyframe | | no gain | | out |

The block size is baked into the trace of a ladder rung, so an entry is (Flash, rung). Rung 111616 carries two cells.

## Design

- agmm_config: the floor from 205e5558cda9 (naming of 968d82851319), reached by an argument, not the env.
- Flash pipeline: own table of rungs with the floor on; off key gives the base byte for byte.
- 10 s first + last: Flash-only ladder with rung 77824 (covers `__init__` and `adopt`/`release`).

## State

- 00:25 PST 12-08: read done, nothing rendered or opened, no code yet.
- Next: rule addendum /home/smarton/fasth3/private/flash/RULE-port-add-1488.txt (+ .sha256) before any new clip;
  then the 10 s first + last commit, its CPU tests, the blx04 job.

## 00:28 PST 12-08 (after compaction 3)
Done: cell list noted; rig of 1474 read (tt-project/t1474/run1474.sh, drive_flash1474.py, chain1474.sh; a job = one
model load + a plan of clips; tree copy of the commit laid over tt-project/worktrees/t1442-build).
Design fixed: `agmm_block_size(k, n, m, floor=False)`; `agmm_kwargs(..., floor_rows=())`; kwarg from pipeline
`_build_transformer` -> transformer -> block -> attention; Flash overrides a base method that returns () with its
table of rungs (rows per device = rung // sp_factor); off key MINIMAX_H3_AGMM_TABLE_FLOOR=0; Flash-only ladder
adds rung 77824 (10 s first + last pads there instead of 82688), also on adopt/release.
Next, in order: (1) rule addendum /home/smarton/fasth3/private/flash/RULE-port-add-1488.txt (+ .sha256, 444),
(2) code + CPU tests for 10 s first + last, tests run on the base too, (3) rig in tt-project/t1488/ (tp-commit),
CPU collect proof, device-lint, chain under ttp detach, hand off waiting.

## State 00:42 PST 12-08 (run 5521, after the coordinator's 00:27 update)
- Rule addendum written 00:29 PST before any clip: /home/smarton/fasth3/private/flash/RULE-port-add-1488.txt
  (sha256 f6f52c1e...e99952). On 1474's rows only 10 s first + last (rung 77824) passes; 5 s first kf misses pulse,
  15 s first kf misses flicker (rung 111616 stays off); 15 s first + last (113664) has no rows.
- Branch: cherry-picks f0f2d48955fe (of 205e5558cda9) and c7938e213166 (of 968d82851319) on 297e7379abb5.
- c3 (in work, uncommitted): floor by rows argument, not env: agmm_block_size(..., floor=), agmm_kwargs(...,
  table_floor_rows), param agmm_table_floor_rows through attention / block / transformer, pipeline hook
  _table_floor_rungs() (base: none; Flash: FLASH_TABLE_FLOOR_RUNGS[(task, TP, SP)], off with
  MINIMAX_H3_AGMM_TABLE_FLOOR=0). Tests to adapt: tests/unit/test_minimax_h3_agmm_pins.py (floor=True), add Flash
  tests in tests/models/minimax_h3/test_flash_minimax_h3.py.
- c4 (not written): Flash's ladder gets rung 77824 (base helper _ladder_with_floor_rungs at ladder set-up; adopt /
  release keep bucket_ladder). This switches the 10 s first + last cell on.
- Served path for Flash (1474 arm D): MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1, bucketed, 4x8 preset ladder.
- 10 s first + last figures: 16.81 = clip with text encode as served (82688); 16.45 = call as served; 16.15 = call
  at rung 77824 floor off; 15.15 = call floor on (15.48 with encode; author 15.22).
- Next: tests, commit c3, c4, rig in tt-project/t1488/ (copy of 1474's run/drive/chain, own blx04-submit.sh),
  device-lint, chain under ttp detach; push waits on the Flash port reaching origin/ltx-rt.

## 01:15 PST 12-08: c3 and c4 committed, device chain running
- Code commits on this branch (land branch later = these four cherry-picked onto origin/ltx-rt, nothing else):
  f0f2d48955fe, c7938e213166 (cherry-picks of 1474's 205e5558cda9, 968d82851319), 5bf7020359ab (c3: the floor is
  Flash's own, by ladder rung; the env flag alone lifts nothing), 98a330c029b2 (c4: Flash's 4x8 ladder gets rung
  77824, so 10 s first + last runs there with the floor; off key MINIMAX_H3_AGMM_TABLE_FLOOR=0).
- CPU tests on 98a330c029b2: 5 files, 324 passed, 3 skipped (tmp/pt.sh; files: test_flash, test_pipeline_flash,
  test_transformer_switch, unit/test_minimax_h3_agmm_pins, test_sol_schedule).
- Fail on the base: c3's tests on c7938e213166 (TypeError floor kwarg; flag alone lifts: (4, 6, 16) == (2, 7, 16);
  AttributeError _table_floor_rungs); c4's tests on 5bf7020359ab: 5 failed (assert 82688 == 77824; AttributeError
  _ladder_with_floor_rungs). Command: W=/home/smarton/fasth3/data/t1488/wt-base tmp/pt.sh <test file>.
- Commit hook check-models-do-not-import-tests fails on the base (models/tt_dit/tools/diffvae_bench.py:756, not ours):
  commits made with SKIP=check-models-do-not-import-tests.
- Rig: tt-project/t1488/ in the project root (tp-commit c68e61c5196d): run1488.sh, drive_flash1488.py, chain1488.sh,
  post1488.py, mktree1488.sh, blx04-submit.sh. Tree copies /home/smarton/fasth3/data/t1488/tree-<sha12>.
- Chain: `ttp detach chain1488` (run 5521), `chain1488.sh 98a330c029b2 297e7379abb5`: arms on, off (head), servedhead,
  servedbase (8-step HyperFlow + LightX2V 5 s text, head against base). Result file
  /home/smarton/fasth3/data/t1488/RESULT.txt, last line `CHAIN1488 DONE`. State tt-project/t1488/chain1488.state.
  LightX2V in the driver is new code (token `l`), never run on a device before this chain.
- Adopt path, by code reading: after adopt on a warmed pipeline the first request at 77824 is built cold and eager and
  drops every rung's denoise trace first (pipeline_minimax_h3.py about 4667-4706); whether one more rung's buffers fit
  is not checked on a device. Tell sulphur.
- Next: read RESULT.txt; apply RULE-port-add-1488.txt (gain line 0.2 s; ON bytes against 1474's flashlb1, OFF against
  flashd1; unchanged cells by sha256). Push waits on
  `git cat-file -e origin/ltx-rt:models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py`; then land branch,
  ttp checks --target origin/ltx-rt, ponytail lane, ttp push, landed note, fasth3-gap-row, sulphur note.
  Remove the git worktree /home/smarton/fasth3/data/t1488/wt-base at the end.

## 01:11 PST 12-08: device chain, ON arm done (job 020)

- Chain `chain1488` started 01:06 PST (detached, rc file `tt-project/state/runs/5521/chain1488.rc`), head 98a330c029b2, base 297e7379abb5.
  Order: on (020, done), off (021, submitted 01:09 PST), servedhead, servedbase. Last line of
  `/home/smarton/fasth3/data/t1488/RESULT.txt` is `CHAIN1488 DONE` when it is over (also on a failed arm).
- Job 020 (ON, rung 77824, 9728 rows/device, bucketed path): calls s42 15.06, s43 15.02, s44 15.39 s
  (median 15.06, mean 15.16; denoise 13.45/13.42/13.37, decode 1.29, forwards about 2.23; host load1 52-58).
  Against 1474's dense arm D as served at 82688: 16.42/16.45/16.74 (median 16.45). Author: 15.22 with encode.
- Bytes: ON on this head = 1474's LB arm (job 993) in frames, audio, final latents and noise on seeds 42, 43, 44.
  So 1474's picture rows for LB stand for this head (addendum 1).
- Picture rows LB against LD (`QUAL-flashlb1-vs-flashld1.txt`, 3-seed means ON/dense-at-77824): flicker text 0.166/0.161
  MISS by the 3 % line, leaves 0.164/0.154 MISS, held frames 9.7/8.7 MISS; pulse, fur, luma, last frame HOLD.
  Addendum 1 tolerates misses inside |LD - D|: recheck each against its tolerance when writing the message.
- Next: read RESULT.txt when the chain is done (OFF calls and OFF vs D1474 bytes, gain line, HEAD vs BASE bytes for the
  8-step HyperFlow and LightX2V clips). Then wait for the Flash port on origin/ltx-rt
  (`git cat-file -e origin/ltx-rt:models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py`), land branch with
  the four code commits only, checks, ponytail lane, push, landed note, gap row, sulphur note.
- VBench of the floor pair still waits: `fasth3-score-bean up` not usable at 01:05 PST (both hosts rc 255).

## 01:17 PST 12-08: ON / OFF read, hand-off state

- Job 021 (OFF, key MINIMAX_H3_AGMM_TABLE_FLOOR=0, rung 82688): calls s42 16.41, s43 16.39, s44 16.74 (mean 16.51; denoise
  14.77, forwards 2.52 then 2.45; load1 31-37). ON mean 15.16: gain 1.36 s a call, the addendum's 0.2 s line holds.
- Bytes: OFF = 1474's D arm (job 756, as served) frames, audio, latents on 3 of 3 seeds. ON = 1474's LB on 3 of 3.
- Picture rows ON against as served D (LB from QUAL-flashlb1-vs-flashld1.txt, D from QUAL-flashld1-vs-flashd1.txt, 3-seed
  means): flicker text 0.166/0.162 HOLD (line 0.167); leaves 0.164/0.158 MISS by 0.001, tolerated (0.004); pulse
  0.0356/0.0363; held 9.7/11.3; fur 1.97/2.01, 1.91/1.89, 2.44/2.41; luma f120 120.8/120.7; last frame 34.24/34.23 dB;
  background kept 0.759/0.759 (LB against LD, GAP-port-1474.txt line 89). Rows from the raw export of lossless frames.
- Job 023 (servedhead) queued 01:12 PST behind task 1491's job 022; servedbase follows. Post step by hand:
  `cd /home/smarton/fasth3/tt-metal/tt-project && harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python t1488/post1488.py`
  (the chain runs it itself at the end and writes RESULT.txt).
- The hand-off writers scratch/handoff1488*.py are removed (run 5701): each wrote one finished run's result.json,
  which is kept in tt-project/state/runs/<run>/; the final hand-off comes from tt-project/t1488/after1488.sh.
- Draft of the sulphur note (send at the landing, with the landed sha; under 4,000 characters):

  Request: when you deploy an ltx-rt head that has <sha> (HyperFlow Flash, matmul table floor), warm one more Flash ladder
  rung, 77824, used by 10 s first + last clips. Nothing else changes on your side.
  What it does: for Flash requests only, the 4x8 ladder gains rung 77824 and the attention matmuls at that rung read the
  block table with a floor. A 10 s first + last clip (243 frames, 1344x768) runs at 77824 instead of 82688.
  Off key: MINIMAX_H3_AGMM_TABLE_FLOOR=0 at load gives the old clip byte for byte (blx04, 3 seeds).
  Seconds per call on blx04 (1 warm + 3 timed, seeds 42/43/44): on 15.06 / 15.02 / 15.39, off 16.41 / 16.39 / 16.74.
  Picture, 3-seed means, on / as served: flicker text 0.166 / 0.162, leaves 0.164 / 0.158 (0.001 over the 3 % line, inside
  the spread of two dense runs), pulse 0.0356 / 0.0363, held frames 9.7 / 11.3 %, fur 1.97 / 2.01, 1.91 / 1.89, 2.44 / 2.41,
  last frame 34.24 / 34.23 dB, background kept 0.759 / 0.759. The clip differs from the same noise (other padded length);
  by eye the same.
  Other models: LightX2V, HyperFlow and the Eros family read the table as before (CPU test; device clips head against
  base: <result of the unchanged-cell jobs>).
  To know: it needs the bucketed path (MINIMAX_H3_DYNAMIC_LENGTH=0, as you serve). If you put Flash on a warmed pipeline
  with adopt, the first request at 77824 runs cold and drops the warm denoise traces once; whether the extra rung fits in
  memory there is not tested on a device. 5 s and 15 s Flash cells are unchanged.
  [Authored by AI]

## 02:08 PST 12-08 (run 5543, after compaction 3): review fix, chain rerun, crop read

Done this run:
- Review (ponytail lane) blocked head 98a330c029b2 on two findings: (1) rung 77824 was picked by token
  count, so a 10 s first-keyframe or text request with a short prompt could land on it; (2) the floor key
  matched on a Wormhole mesh. Both fixed in `bd5a77207f8c` (branch head): `_request_ladder(keyframe_anchors)`
  gives the table-floor rung only to requests with both a first and a last keyframe; `_table_floor_rungs()`
  is `()` unless `is_blackhole()`. Committed with `SKIP=check-models-do-not-import-tests` (fails on the base
  in models/tt_dit/tools/diffvae_bench.py:756, not ours); every other hook ran and passed.
- CPU tests on bd5a77207f8c (tmp/pt-head.log): 324 passed, 3 skipped. The head's test_flash_minimax_h3.py on
  the 98a330c029b2 code (tmp/pt-base.log): 14 failed, 18 passed, so the new tests bite.
- Rung 77824 at 1344x768, 10 s, first + last: measured packed sequence 77690 with a 272-token text part; the
  rung has room for a text part up to 406 tokens; a longer prompt runs at 82688 as before (no gain, no change).
- Device chain relaunched on the exact fix head: `ttp detach chain1488b ... chain1488.sh bd5a77207f8c
  297e7379abb5`, driver pid 119869 (tt-project/t1488/chain1488.pid), log
  tt-project/state/runs/5543/chain1488b.log. Arm `on` = blx04 job 038 (submitted 01:58 PST; third in line at
  02:03). `off` and `servedhead` follow one at a time; `servedbase` is adopted from job 028 (base commit
  unchanged). The earlier head's run is kept in tt-project/t1488/run-98a330c029b2/,
  /home/smarton/fasth3/data/t1488/out-98a330c029b2/ and RESULT-98a330c029b2.txt.
  Result file: /home/smarton/fasth3/data/t1488/RESULT.txt (last line `CHAIN1488 DONE`).
- Wait probe tt-project/t1488/wake1488.sh: exit 1 while the chain runs or the Flash port is not on
  origin/ltx-rt; exit 0 when the chain ended with a pair that is not byte-identical (needs a read), when the
  driver is gone with no result (relaunch the same command, it adopts recorded jobs), or when all three pairs
  hold and the Flash pipeline file is on origin/ltx-rt (land).
- Crops and difference read (rule addendum, before line 4 decides), from the raw frames of the 98a330c029b2
  run (ON flashon1, OFF flashoff1), script scratch/look1488.py, output
  /home/smarton/fasth3/data/t1488/post-look/ (crops-s4x.png, frames-s4x.png, diff.txt, diff-s44.mp4):
  same scene and composition on all three seeds; same motion, poses a few pixels apart mid-clip (rabbit and
  hedgehog at f8-f180); no artifact in ON that OFF lacks; fur crop sharpness within about 4 %; no colour or
  brightness shift (mean signed Y -0.08 / +0.08 / +0.01). Mean abs luma difference 2.95 / 2.53 / 2.77 grey
  levels (s42 / s43 / s44), max 6.60 / 4.98 / 5.77, PSNR 26.78 / 27.90 / 27.31 dB; frames 0 and 242 differ by
  0.5-0.7. Not checked: the difference mp4 was not watched end to end, only frames 0, 8, 24, 60, 120, 180 and
  242 were viewed; audio was not compared by ear.
- VBench: both routes down at 02:02 PST (`fasth3-score-bean up` rc 75, `fasth3-exabox-conn up` rc 1). The list
  is ready: /home/smarton/fasth3/data/t1488/vb/list.txt (6 rows: 1474's flashlb1 = floor on, flashd1 = floor
  off, ex4s seeds 42 / 43 / 44, three fast dimensions). Start it, never on blx04, once
  `tt-project/harness/bin/fasth3-score-bean up` passes:
  `ttp detach vb1488 --idle-ok "waits on the scoring host" -- tt-project/harness/bin/fasth3-score --list /home/smarton/fasth3/data/t1488/vb/list.txt`
- Task 1491's measured forward split (to the user at 02:00 PST): attention 1,476 ms of a 2,207 ms forward,
  6 forwards of attention = 8.86 s. Its ranked cut list is not in yet. Not taken (coordinator, 01:35 PST):
  low-fidelity attention matmuls (flicker 0.304 against 0.166) and Sol attention on Flash text requests.

Exact next step (a later wake, when wake1488.sh exits 0):
1. Read /home/smarton/fasth3/data/t1488/RESULT.txt: ON = 1474's LB 3 of 3, OFF = 1474's D 3 of 3, head = base
   2 of 2, byte for byte; ON / OFF call seconds. `tp-commit` the rewritten lint and collect logs in
   tt-project/t1488/.
2. Start the VBench list if a route is up (else say it is not in).
3. Landing, only when `git cat-file -e origin/ltx-rt:models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py`
   passes: land branch off origin/ltx-rt with only f0f2d48955fe, c7938e213166, 5bf7020359ab, 98a330c029b2,
   bd5a77207f8c cherry-picked (rerun the cell's job if a file under it changed in the rebase);
   `git diff --numstat origin/ltx-rt...HEAD` (own change about 250 added lines, under 400);
   `ttp checks --target origin/ltx-rt`; ponytail lane on the land head; `ttp push --detach`;
   `ttp note "landed: <sha> ..."` naming the skipped hook and why; `bin/fasth3-gap-row`; the sulphur note
   below; `ttp obligation receipt o569`.
4. 15 s cells (rungs 111616 and 113664): rule addendum 2 before any new clip, a second dense arm at 15 s for
   the spread, then ON / OFF jobs (600 s each, never 1200), 15 s first + last with ladder and floor.

Sulphur note draft (replaces the 01:17 draft; send after the landing, fill <sha>):
  FastH3: HyperFlow Flash on ltx-rt <sha> runs the 10 s first + last cell (1344x768, Blackhole 4x8) at its own
  ladder rung 77824 with the matmul block-table floor on. Nothing for you to set. blx04, same noise, 3 seeds:
  15.16 s a call against 16.51 s as it was (gain 1.36 s; the author's table says 15.22 s).
  What changes: only Flash requests that carry both a first and a last keyframe, with a text part up to 406
  tokens (measured request: 272). A longer prompt runs at rung 82688 as before. Every other Flash request and
  LightX2V, HyperFlow and the Eros family read the table and the ladder as before (served HyperFlow and
  LightX2V 5 s text clips byte-identical, head against base).
  Off switch: MINIMAX_H3_AGMM_TABLE_FLOOR=0 at load.
  Warm-up: rung 77824 is one more rung to warm after the switch to Flash; a first request on it cold drops the
  warm denoise traces once. Its warm-up time and memory were not measured on a device.
  Picture, on against off (3-seed means): text flicker 0.166 / 0.162, leaves 0.164 / 0.158, pulse 0.0356 /
  0.0363, held frames 9.7 / 11.3 %, last frame against the last picture 34.24 / 34.23 dB, background kept
  0.759 / 0.759. Crops: same scene and motion, poses a few pixels apart mid-clip, no new artifact. VBench
  rows: <in / not in yet>.
  Left to 8.0 s: about 7.1 s. Task 1491's measured split: attention is 1,476 ms of a 2,207 ms forward; its
  ranked cut list is not in yet. 15 s cells follow, each with its own rows.
  Pre-commit: hook check-models-do-not-import-tests was skipped (it fails on the base in
  models/tt_dit/tools/diffvae_bench.py, not on this change); all other hooks ran.
  [Authored by AI]

## 02:14 PST 12-08 (run 5543, after compaction 4): the 15 s first + last cell prepared

Done since 02:08 PST:
- Code commit `59c3debd2a7d` (branch head): `FLASH_TABLE_FLOOR_RUNGS = {("t2va", 4, 8): (77824, 113664)}` and its
  tests. `tmp/pt-c6.log`: test_flash_minimax_h3.py + test_minimax_h3_agmm_pins.py, 55 passed. The five-file run on
  this head is not done yet. Made with `SKIP=check-models-do-not-import-tests` (base failure in
  models/tt_dit/tools/diffvae_bench.py:756, not ours), all other hooks ran.
  It is cell 2: it lands alone, after the 10 s cell, and only if its rows pass rule addendum 2.
- Rule addendum 2, written 02:09 PST before any 15 s clip: `/home/smarton/fasth3/private/flash/RULE-port-add2-1488.txt`.
  ON = head, OFF = head with MINIMAX_H3_AGMM_TABLE_FLOOR=0. Valid arm: ON log shows bucket 113664, OFF 120320.
  Gain line 0.2 s on 3 timed clips. A picture miss at 15 s is tolerated only within the spread of two dense
  no-floor arms at 15 s (OFF at 120320 and 1474's arm LD at 362 frames, rung 113664 without floor, with 1474's rig);
  until that arm has run every miss is a MISS. Unchanged: 10 s clips on this head byte-identical to bd5a77207f8c's.
- Tree copy `/home/smarton/fasth3/data/t1488/tree-59c3debd2a7d`; `run1488.sh ... check` ok for flashon15, flashoff15.
- Second chain driver `tt-project/t1488/chain1488c.sh <head> <head>` (root): waits for chain 1's RESULT.txt
  (`CHAIN1488 DONE`), then arms on15, off15 (plan wex4s-n362-f6-e-s44 + seeds 44, 42, 43) and on10c (the 10 s plan);
  600 s jobs, preemptable; ends with `/home/smarton/fasth3/data/t1488/RESULT15.txt`, last line `CHAIN1488C DONE`.
  Launch: `ttp detach chain1488c --idle-ok "waits on the blx04 broker" -- bash tt-project/t1488/chain1488c.sh 59c3debd2a7d 59c3debd2a7d`
- Chain 1 (`chain1488b`, head bd5a77207f8c): arm on.1 = blx04 job 038, pending at 02:12 PST.

Exact next step (a wake):
1. Chain 1: read `/home/smarton/fasth3/data/t1488/RESULT.txt` (pairs on / off / served head against base). tp-commit
   changed and new rig files in the root.
2. Chain C: read `RESULT15.txt`; check the buckets in the job logs (113664 on15, 120320 off15); seconds a call on15
   against off15 (3 timed clips each); on10c byte-compare with chain 1's flashon1 clips; picture rows and crops
   (rule addendum 2) before any line decides; the LD15 spread arm with 1474's rig if a row misses.
3. VBench: `fasth3-score-bean up`, then the `ttp detach vb1488 ...` line of the 02:08 section.
4. Landing, once `git cat-file -e origin/ltx-rt:models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py`:
   land branch off origin/ltx-rt with f0f2d48955fe, c7938e213166, 5bf7020359ab, 98a330c029b2, bd5a77207f8c only;
   `ttp checks --target origin/ltx-rt`; ponytail lane on the land head; `ttp push --detach`; landed note (names the
   skipped hook); `bin/fasth3-gap-row`; sulphur note; `ttp obligation receipt o569`. Then 59c3debd2a7d alone if its
   rows pass.

## 02:24 PST 12-08 (run 5543): chain C launched, hand-off

- Five test files on head 59c3debd2a7d (`tmp/pt-c6-all.log`): 324 passed, 3 skipped.
- Chain C runs detached: `chain1488c` (log `tt-project/state/runs/5543/chain1488c.log`, pid file
  `tt-project/t1488/chain1488c.pid`); it sleeps until chain 1's RESULT.txt ends with `CHAIN1488 DONE`.
  If its driver is gone with no RESULT15.txt, relaunch the same command (it adopts its jobs).
- `tt-project/t1488/wake1488.sh` (the hand-off's retry_when) now also exits 0 when RESULT15.txt is done and
  `/home/smarton/fasth3/data/t1488/READ15` does not exist (touch it after the read), or when chain C's driver is gone.
- GitHub from blx04 at 02:20 PST: `git ls-remote origin` fails: ssh finds no identity for GitHub here (the agent is
  not forwarded) and GitHub answers with its access-rights line. No key, login or tunnel is made for it
  (coordinator, 00:15 PST). Local origin/ltx-rt is 9ef37adb150f (12-07 13:23 PST) and has no Flash pipeline file.
- VBench: `fasth3-score-bean up` at 02:15 PST: neither Beanfield host answers (rc 255). Nothing scored.
- The spread arm for 15 s (rule addendum 2): two dense runs at the same rung give the same bytes (the 10 s OFF arm
  equals 1474's D, 3 of 3), so the second dense arm must sit at the other padded length: rung 113664 with no floor.
  Task 1474's rig can do it: label `flashld*` sets `T1474_LADDER=${T1474_RUNGS:-73728,75776,77824}`
  (`tt-project/t1474/run1474.sh:63`, tree `/home/smarton/fasth3/data/t1474/tree-5335e68f5e7e`), so the job needs
  `T1474_RUNGS=113664`, a new label (e.g. flashld15, never overwrite flashld1) and plan
  `wex4s-n362-f6-e-s44,ex4s-n362-f6-e-s44,ex4s-n362-f6-e-s42,ex4s-n362-f6-e-s43`. No spec of 1474 has used
  T1474_RUNGS yet, and its rig writes under /home/smarton/fasth3/data/t1474/out: use a copy of the rig that writes
  under /home/smarton/fasth3/data/t1488 instead. Needed only if a 15 s picture row misses its line.
- Rung 111616 cells (15 s text, 15 s first keyframe) and 5 s first keyframe: not started. They need their own rule
  addendum before clips, a spread arm at another padded length, and `_request_ladder` cannot switch a preset rung by
  request kind as it is (111616 serves all kinds at 15 s).

## 04:15 PST 12-08 (run 5578): both chains read, ROWS note posted, 15 s picture rows and VBench waiter started

Coordinator update 04:06 PST: tp-commit post1488.py (done, f08680e6f539), post `ROWS flash floor` (done, text in
scratch/rows-note-0408.txt; one correction note: time stamp and VBench not started), say which cells are ready, then
wait only for the Flash port on origin/ltx-rt. No new device job unless a cell's exact-head test is missing: the 15 s
spread arm (rung 113664, floor off) is NOT submitted. GitHub refuses from blx04 until about 09:00 PST: no key, login, tunnel.

- Chain 1 (head bd5a77207f8c, /home/smarton/fasth3/data/t1488/RESULT.txt): ON job 038 15.13 / 15.08 / 15.38 (mean 15.20),
  OFF job 043 16.41 / 16.43 / 16.74 (mean 16.53); ON = 1474's LB and OFF = 1474's D byte for byte 3 of 3; served head
  (job 048) = base 297e7379abb5 (job 028) 2 of 2 (HyperFlow 7.54 | 7.55, LightX2V 4.30 | 4.34). The 10 s cell is ready.
- Chain C (head 59c3debd2a7d, RESULT15.txt, read with `post1488.py 15` -> /home/smarton/fasth3/data/t1488/READ15.txt):
  ON15 job 053 29.26 / 28.88 / 29.41 (mean 29.18, bucket 113664), OFF15 job 066 29.78 / 29.59 / 30.00 (mean 29.79,
  bucket 120320): gain 0.61 s a clip, per forward 4.41 against 4.53 s (x 6 = 0.72 s). ON10C job 072 = chain 1's ON 3 of 3.
  Marker /home/smarton/fasth3/data/t1488/READ15 touched.
- 15 s picture rows: `tt-project/t1488/qual1488.sh flashon15 flashoff15 n362` (copy of 1474's tool, QUAL_ONLY
  'ex4s-n362-f6-e-*'), detached 04:07 PST, log and rc in tt-project/state/runs/5578/qual1488.{log,rc}; table
  /home/smarton/fasth3/private/flash/timings/QUAL-flashon15-vs-flashoff15-n362.txt, look files under
  /home/smarton/fasth3/data/t1488/post/flashon15-vs-flashoff15/look. After the read: `touch /home/smarton/fasth3/data/t1488/READ15Q`.
  Rule addendum 2: crops and the difference video are read before line 4 decides; a miss is a MISS (no spread arm ran),
  and then commit 59c3debd2a7d is left out.
- VBench: no route at 04:08 PST (Beanfield hosts do not answer, exabox connection down). The list has 12 clips
  (/home/smarton/fasth3/data/t1488/vb/list.txt: LB / D 10 s and ON15 / OFF15). `tt-project/t1488/vbwait1488.sh` runs
  detached (rc tt-project/state/runs/5578/vbwait1488.rc) and starts `fasth3-score --list` when a route is up.
  After the read: `touch /home/smarton/fasth3/data/t1488/READVB`.
- Probe: `bash tt-project/t1488/wake1488.sh` (exit 0: picture rows ended unread, VBench ended unread, or the Flash file is
  on origin/ltx-rt).
- Next: read the 15 s rows and decide the cell; when the Flash file is on origin/ltx-rt and GitHub answers, land the five
  10 s commits as the recipe above says (then 59c3debd2a7d alone if its rows hold), with the landed note (skipped hook
  named), fasth3-gap-row, the sulphur note and `ttp obligation receipt o569`.

## 04:22 PST 12-08 (run 5578): the 15 s first + last cell is NOT taken

- Picture rows ON15 against OFF15 are in (qual1488 rc 0, `/home/smarton/fasth3/private/flash/timings/QUAL-flashon15-vs-flashoff15-n362.txt`,
  marker READ15Q touched). Three lines MISS: held frames 3.3 / 1.7 %, fur detail frame 120 2.19 / 2.36 (seed 42 1.84 / 2.33),
  luma frame 120 111.5 / 109.7 (seed 44 90.9 / 85.7). Everything else holds; background kept 0.759 / 0.759
  (`scratch/bgkept15.sh`, raw json under `.../post/flashon15-vs-flashoff15/bgkept/`).
- By eye (qual's seed-44 chest and quills sheets, `/home/smarton/fasth3/data/t1488/post-look15/crops-s42.png` from
  `LOOK_ROOT=/home/smarton/fasth3/data/t1488/out LOOK_OUT=.../post-look15 LOOK_SUF=15 LOOK_N=362 fasth3-cpu python scratch/look1488.py all`):
  both arms clean, but two samples of the same scene (seed 42 frame 120: eyes shut and arms down ON, eyes open and
  arms out OFF). No spread arm ran, so by rule addendum 2 each miss is a MISS: commit 59c3debd2a7d stays off the
  land branch. Follow-up in the hand-off: the spread arm (needs an order for a device job).
- Both arms darken on seed 44 at 15 s (124.5 -> 99.2 / 101.6 at f24 -> 90.9 / 85.7 at f120): not the floor; follow-up.
- Note posted 04:20 PST (`scratch/rows-note-15s.txt`).
- EXACT NEXT STEP: nothing until the probe `bash tt-project/t1488/wake1488.sh` passes. Then: (a) if it names the
  VBench list, read `/home/smarton/fasth3/data/t1488/vb/*.fast.log`, post the rows, `touch /home/smarton/fasth3/data/t1488/READVB`;
  (b) if the Flash file is on origin/ltx-rt, land ONLY the five 10 s commits (f0f2d48955fe, c7938e213166, 5bf7020359ab,
  98a330c029b2, bd5a77207f8c) per the landing recipe above; 59c3debd2a7d is not cherry-picked.

## 04:30 PST 12-08 (run 5586): the 15 s spread arm is submitted (coordinator order of 04:17 PST)
- Order: do not leave the 15 s first + last cell "not taken" on rows that compare different poses; run the spread arm
  of rule addendum 2 as ONE blx04 job (600 s, preemptable, never 1200), compute its rows on CPU, read the three missed
  lines against the dense-to-dense spread, judge by the addendum as written, post ONE note `ROWS flash floor 15 s spread`.
  No other new device job. The 10 s stack still lands first; the 15 s read never holds it.
- Spread arm = label `flashld15` in `tt-project/t1488/run1488.sh` (root, tp-commit 81fb20dce217): head 59c3debd2a7d with
  `MINIMAX_H3_AGMM_TABLE_FLOOR=0` (no floor, Flash's own rungs off) and `T1488_LADDER=113664` (113664 as a plain rung
  through the pipeline's `bucket_ladder`), the same model as 1474's arm LD. Plan: 1 warm + seeds 44, 42, 43.
- Chain `tt-project/t1488/chain1488d.sh` (one arm, no second job on exit 7), launched with ttp detach as `chain1488d`
  (pid in `tt-project/t1488/chain1488d.pid`, log `chain1488d.log`, state `chain1488d.state`). It submitted blx04 job 085
  at 04:23 PST (queued behind 082 and 084; host load at submit 171 / 138 / 92, other projects' processes). Result file:
  `/home/smarton/fasth3/data/t1488/RESULT15S.txt`, last line `CHAIN1488D DONE`. If the driver is gone with no result:
  relaunch the same command, it adopts job 085 from its state file.
- CPU rows: `tt-project/t1488/post1488d.sh` (tp-commit 08e65cf84edb), detached as `post1488d` in run 5586: waits for the
  result file, then `QUAL_ONLY='ex4s-n362-f6-e-*' bash qual1488.sh flashld15 flashoff15 n362` -> table
  `/home/smarton/fasth3/private/flash/timings/QUAL-flashld15-vs-flashoff15-n362.txt` (cells LD15/OFF15), look files under
  `/home/smarton/fasth3/data/t1488/post/flashld15-vs-flashoff15/look/`. rc file
  `tt-project/state/runs/5586/post1488d.rc` (exit 3: no timed clip kept).
- Probe: `bash tt-project/t1488/wake1488.sh` passes when post1488d ended (until `/home/smarton/fasth3/data/t1488/READ15S`
  exists), when the driver is gone with no result, when the Flash file is on origin/ltx-rt, or when the VBench list ended.
- Reader: `python scratch/spread15.py` (python_env) prints the timing split of ON15 / OFF15 / LD15 from the clip records
  and the three lines against the spread. Already in: ON15 29.41 / 29.26 / 28.88 = 29.18 s (4.410 s a forward x 6 = 26.46
  + decode 2.11 + set-up 0.08 + before denoise 0.42 + audio 0.07 + tail 0.03, residue 0.00); OFF15 30.00 / 29.78 / 29.59
  = 29.79 s (4.526 x 6 = 27.16 + decode 2.03 + 0.09 + 0.42 + 0.07 + 0.02, residue 0.00). Gain 0.61 s = 6 x 0.116 = 0.70
  on forwards, minus 0.08 on decode (host-side, load 46-31 against 31-30). Author's table 27.77 s: gap 1.41 s on, 2.02 off.
- "Misses by" in the addendum: judged by the stricter reading (the ON - OFF difference of the three-seed means must be no
  larger than |OFF - LD| of the same measure); the amount past the line's own threshold is printed beside it. Misses to
  judge: held frames 3.3 / 1.7 % (diff +1.7), fur detail f120 2.19 / 2.36 (diff -0.17, 0.07 past the line), luma f120
  111.5 / 109.7 (diff +1.8, 0.8 past the line).
- Ledger: blx04 change #8160 (the data folder, until the task ends).
- EXACT NEXT STEP (next wake): (1) `cat /home/smarton/fasth3/data/t1488/RESULT15S.txt /home/smarton/fasth3/data/t1488/out/flashld15/load.txt`;
  validity: `grep -c "bucket 113664" out/flashld15/run.log` (or the job log), clip json `extra_rungs` "113664", switches
  line with `MINIMAX_H3_AGMM_TABLE_FLOOR=0`. (2) Read the 2x crop sheets and the difference sheet under
  `post/flashld15-vs-flashoff15/look/` BEFORE the numbers. (3) `python scratch/spread15.py`. (4) Judge by rule addendum 2
  as written; `touch /home/smarton/fasth3/data/t1488/READ15S`. (5) ONE note `ROWS flash floor 15 s spread`: seconds per
  clip (on 29.18, off 29.79, LD, author's 27.77), the gaps, the reconcile line, the three lines against the spread, the
  verdict, host load beside the rows, and whether only 2 timed clips fit. (6) If the cell passes: 59c3debd2a7d joins the
  land branch as its own commit on top of the five 10 s commits; if a line still misses but going ahead looks right, say
  so as a recommendation with every number, the coordinator decides. (7) Landing recipe above, once the Flash file is on
  origin/ltx-rt and GitHub answers. VBench stays owed (fasth3-score only).

## Run 5591, 04:57 PST 12-08: the 15 s spread arm read; the 15 s cell does not pass

- Spread arm ld15 (blx04 job 085, label flashld15, dense, no floor, rung 113664): rc 0, 1 warm + 3 timed clips fit one
  600 s job (about 211 s). Valid: `bucket 113664` on all 4 clips, `extra_rungs` 113664; the no-floor switch is the
  label's own setting in `tt-project/t1488/run1488.sh` (flashld*), not seen as a line in the run log.
- Seconds (seeds 44 / 42 / 43, mean; author's table 27.77 s): floor on 29.18 (1.41 over), off 29.79 (2.02 over),
  spread arm 30.57 (2.80 over). Per forward 4.410 / 4.526 / 4.680 s. The floor gains 0.61 s against as served, 1.39 s
  on its own rung. `scratch/spread15.py` prints the reconcile lines and the load.
- Rule addendum 2 as written, on minus off against |off minus spread arm|: held frames +1.67 against 1.67 TOLERATED
  MISS; fur f120 -0.17 against 0.45 TOLERATED MISS; luma f120 +1.80 against 0.63 MISS. Cell does not pass.
  The luma miss is seed 44 alone (f120: on 90.9, off 85.7, spread arm 87.2, from 124.5 at frame 0).
- Crops spread arm against off: `/home/smarton/fasth3/data/t1488/post-look15s/` (`LOOK_ON=ld scratch/look1488.py`;
  the panes say ON but show the spread arm). Clean, no new artifact; same pose change as the floor arm showed.
  Slip: the QUAL table was printed before the crops were opened; the crops were read before the verdict.
- Posted: note `ROWS flash floor 15 s spread` (`scratch/rows-note-15s-spread.txt`), with the recommendation to take
  the cell with the miss told; the coordinator decides. `READ15S` touched. o569 progress recorded.
- VBench: waiter alive, no route (yyz2-d26u02 and yyz2-d35u08 do not answer). Flash file not on origin/ltx-rt
  (9ef37adb150f).
- Next step: wake on `bash tt-project/t1488/wake1488.sh`. Flash file on origin/ltx-rt and GitHub answers: land the five
  10 s commits only (recipe above, lines 185-250). 59c3debd2a7d joins only on the coordinator's word. VBench list
  ended: read the logs, post the rows, `touch /home/smarton/fasth3/data/t1488/READVB`.

## Run 5596 (12-08, from 05:00 PST): the 15 s cell is taken, both cells built as land heads, landing scripts

- Coordinator's word of 05:00 PST (spec `## Update`): the 15 s first + last cell is taken under the user's standing
  rule (msg 3135), with the miss told: luma at frame 120 +1.80 grey levels against a dense spread of 0.63; held frames
  and fur at frame 120 inside the spread; VBench owed. Each cell lands alone; off key `MINIMAX_H3_AGMM_TABLE_FLOOR=0`.
- 15 s background row (asked before it goes on): holds, lowest share kept per seed with / without the rung
  0.758 / 0.758, 0.759 / 0.759, 0.759 / 0.759. Note `ROWS flash floor 15 s background` posted.
- Land heads (local only, nothing pushed), both on the Flash land head 297e7379abb5 (task 1456's, task 1457 pushes it):
  - 10 s: branch `...--land`, head ef3e3b2b214c, 5 commits, 217 added lines, checked out in worktree
    `tt-project/worktrees/t1488-land`. Product code equal to the device-tested head bd5a77207f8c.
  - 15 s: branch `...--land15`, head 398c2153512f = ef3e3b2b214c + 1 commit (message: data/t1488/land/msg15.txt,
    states the luma miss and that VBench is owed). Product code equal to the device-tested head 59c3debd2a7d.
- Independent review (opus subagent, ponytail method): Ship on both heads. Two non-blocking notes on the 10 s change:
  (1) with `bucket_denoise=False` (legacy, not served) a text-only or start-picture request that rounds to exactly
  77824 or 113664 tokens takes the floor blocking, never measured: `_table_floor_rungs` should also return `()` then;
  (2) no test asserts `_denoise` passes `keyframe_anchors` / `agmm_table_floor_rows` through. Both are a follow-up.
- `ttp push` gate (read in harness `runtime/ttp/push.py`): pushes the cwd worktree's HEAD, rebases onto the fetched
  tip itself, runs the checks on the rebased head. Plain `ttp push` from a code task needs `ttp checks` passed on
  exactly HEAD in that worktree by a run of this task; `--land` needs a harness-recorded review (not mine to make).
  ponytail.json only over 400 added lines. Others' unlanded commits would ride along: the land head must sit on
  origin/ltx-rt with only my commits (land1488.sh picks my commits onto the tip when the base is not on it).
- `ttp checks --target origin/ltx-rt --detach --worktree .../t1488-land` on ef3e3b2b214c: pid 2060217, run dir
  `tt-project/state/runs/5596` (checks.out / .rc / .log), was waiting for a host checks slot at 05:30 PST.
  The 15 s head has no checks pass yet: land1488.sh starts them in its 15 s stage.
- Landing scripts in the project root, `tt-project/t1488/` (state in `/home/smarton/fasth3/data/t1488/land/`):
  - `land1488.sh` (a worker run only): stage 10s, then 15s once `landed-10s.sha` exists. Exit 0 = push or checks
    started, it names the hand-off file to copy to `$TTP_RUN_DIR/result.json`; 1 Flash port not on origin/ltx-rt;
    75 GitHub silent; 2 worktree dirty; 3 a standard-tier run must judge (product code differs from the tested head:
    one 600 s preemptable blx04 job, never 1200; pick conflict; failed checks); 5 refused; 7 both landed.
  - `push-probe1488.sh` (retry_when of the push wait), `after1488.sh` (on_pass_cmd: landed note, note to sulphur from
    `sulphur-10s.txt` / `sulphur-15s.txt`, obligation o569 progress or receipt; exit 10 after the 10 s cell = run
    land1488.sh again for the 15 s cell).
  - `wake1488.sh`: now also needs GitHub to answer before it reports the Flash port.
- Gap table: no Flash row in `fasth3-rows-owners.json`, so no `fasth3-gap-row` call applies.
- VBench: 12 rows in `/home/smarton/fasth3/data/t1488/vb/list.txt`, waiter `vbwait1488.sh` (pid 2789385) alive, no
  scoring host answered. Owed for both cells; read `vb/*.fast.log`, post rows, `touch data/t1488/READVB`.
- Exact next step: when `bash tt-project/t1488/wake1488.sh` exits 0 with the Flash line, run
  `bash /home/smarton/fasth3/tt-metal/tt-project/t1488/land1488.sh` and copy the hand-off file it names.
- Hand-off of run 5596 (05:35 PST): scripts committed in the root as 6c59b5fc26c0 (tp-commit); state files
  `data/t1488/land/checks-10s.run` / `.head` name run 5596's detached checks on ef3e3b2b214c (still waiting for a
  host slot); land1488.sh writes `handoff-<stage>-push.json` or `handoff-<stage>-checks.json` there. Milestone note
  and o569 progress posted. Waiting on `bash tt-project/t1488/wake1488.sh`, wake tier light. Dry runs done:
  the probe (exit 1), land1488.sh's checks-running branch, after1488.sh's refusals; the pick and push branches have
  not run (the Flash port is not on origin/ltx-rt).

## Run 5616 (12-08, 05:40-06:00 PST / 08:40-09:00 EST): VBench rows read, 15 s imaging_quality is a MISS

- VBench list ended (rc 0, 12 clips, yyz2-d26u02 through `fasth3-score --list`); the two second dense arms were then
  scored the same way (`vbspread1488`, 6 clips, rc 0, list `data/t1488/vb/list-spread.txt`). Logs
  `/home/smarton/fasth3/data/t1488/vb/*.fast.log`; table: `python3 -I /home/smarton/fasth3/data/t1488/vb/vbtable.py`.
- Rule: `/home/smarton/fasth3/private/flash/RULE-port-add3-1488.txt` (sha256 98aff5a2..., read-only), written 05:43 PST
  AFTER the ON / OFF rows were read and BEFORE the second dense arms were scored (it says so). Line: 3-seed mean ON
  not below OFF per dimension; below by no more than |LD - OFF| of the same cell = tolerated miss; beyond = MISS,
  to the coordinator with a recommendation, not decided here.
- Rows, 3-seed means ON / OFF (diff; spread):
  - 10 s (flashlb1 / flashd1, LD flashld1): subject 0.97448 / 0.97480 (-0.00032; 0.00049) TOLERATED MISS;
    background 0.98434 / 0.98389 (+0.00045; 0.00114) holds; imaging 0.78424 / 0.78372 (+0.00052; 0.00040) holds.
  - 15 s (flashon15 / flashoff15, LD flashld15): subject 0.97345 / 0.97252 (+0.00093; 0.00056) holds; background
    0.98206 / 0.98139 (+0.00067; 0.00057) holds; imaging 0.78708 / 0.78792 (-0.00084; 0.00077) MISS by 0.00007
    (ON below OFF on all 3 seeds: 0.7842 / 0.7849, 0.7865 / 0.7867, 0.7905 / 0.7922; LD mean 0.78714).
- Note `ROWS flash floor VBench` posted (2 parts, texts in scratch/vbnote1.txt, vbnote2.txt). Recommendation given:
  take the 15 s cell with the number told (0.1 % of the score, level with the second dense arm, off key). Not mine
  to decide: `land1488.sh` now holds the 15 s stage (exit 3) until `/home/smarton/fasth3/data/t1488/land/vb15.go`
  exists; the run that reads the coordinator's word in the spec touches it (or drops the 15 s cell on a no).
- 15 s land commit reworded (message only, same tree and parent): 398c2153512f -> c6ef2107d531 on branch
  `...--land15`; it states the VBench rows and both misses. Product code still equal to tested head 59c3debd2a7d.
  Old message kept in `data/t1488/land/msg15-398c2153512f.txt`. `land1488.sh` REV updated.
  `ponytail-398c2153512f.json` names the old head (same code); the 15 s head is 1 commit, far under 400 lines.
- Landed-note and sulphur texts now carry the VBench rows: `tt-project/t1488/vb-10s.txt`, `vb-15s.txt`,
  `vb-receipt.txt`, `vb-msg.txt` (read by `after1488.sh`), `sulphur-10s.txt`, `sulphur-15s.txt` (the 15 s note says
  two lines missed). `wake1488.sh` wait line no longer names a VBench route. Root commits 7f8bb9e4d23b,
  45ece82d034c, b371c534cbad (tp-commit).
- Run 5596's detached checks on ef3e3b2b214c never ran ("stopped waiting for a host-wide checks slot: task #1488
  moved to run 5615", host load 57 on 32 cores). Its state files were moved to `data/t1488/land/stale-5596/`, so
  `land1488.sh` starts the checks again when the push asks for them. No checks started in this run: the land head
  changes when the Flash port lands rebased, and a waiting checks run is stopped when the task moves to another run.
- `data/t1488/READVB` touched. `bash tt-project/t1488/wake1488.sh`: exit 1, "waits on the Flash port on
  origin/ltx-rt and on GitHub from blx04".
- Exact next step: when the probe exits 0 with the Flash line, run
  `bash /home/smarton/fasth3/tt-metal/tt-project/t1488/land1488.sh` and copy the hand-off file it names. After the
  10 s landing the 15 s stage exits 3 until `vb15.go` exists: read the spec's updates for the coordinator's word first.

## Run 5665 (10:16 EST 12-08 on): the Flash port is on ltx-rt, land heads on the tip, one blx04 job per land head

- Coordinator update 10:16 EST: the two floor cells are the next landings owed (o600). Flash port on origin/ltx-rt
  since 07:12 PST, tip 74111facfc6f (task 1487's colour trim e1004b93bcb6 below it). Review task 1515 passed the six
  commits 297e7379abb5..c6ef2107d531 (review only); its lean cuts go to another task, not folded in.
- Land heads (my commits picked onto the tip, range-diff equal to the reviewed ones):
  - 10 s: **2cb1d70adf6513be7f7c47df874d0a66f63bef3c** = branch `...--land`, the land worktree's HEAD (5 commits, 217
    added lines). `ttp checks --target origin/ltx-rt` PASSED on it (run 5665, 4 checks, on yyz2-d26u02).
  - 15 s: **cd235c0fd4782d67149f15d01658c2e778b31334** = branch `...--land15` (the 10 s head + rung 113664 commit).
    Its checks are started by land1488.sh after the 10 s cell landed.
- Product code under the land heads differs from the first tested heads (bd5a77207f8c, 59c3debd2a7d): chroma_ramp.py,
  pipeline_minimax_h3.py, policy.py of task 1487. So the spec's "one 600 s preemptable blx04 job on that head, never
  1200" runs per land head: `tt-project/t1488/chain1488e.sh <H10> <H15>` (detached as chain1488e from run 5665;
  log/results/state in tt-project/t1488/chain1488e.*; result /home/smarton/fasth3/data/t1488/RESULTLAND.txt).
  Arms on10t (label flashon10t) then on15t (flashon15t), 1 warm + 3 timed each, served keys.
- Model-free gate after each arm (in the chain): `post1488.py land <label> <ref>` byte-compares with flashon1 /
  flashon15; writes `/home/smarton/fasth3/data/t1488/land/tested-<st>.sha` + `row-<st>.txt` (carried over) or
  `tested-<st>.diff` (a standard-tier run judges). Probe: `bash tt-project/t1488/probe1488e.sh <10s|15s>`.
- land1488.sh and after1488.sh now take TEST from `tested-<st>.sha`; land1488.sh hands off a light wait
  (`handoff-<st>-device.json`) while the verdict is owed; the sulphur texts carry `<LANDROW>` (the land-head row).
- **Exact next step**: once `probe1488e.sh 10s` passes, run `bash tt-project/t1488/land1488.sh` and follow its codes
  (0: copy the hand-off file it names to $TTP_RUN_DIR/result.json; the push wait's on_pass_cmd is after1488.sh, which
  posts the landed note, the note to sulphur and the o569 progress; then land1488.sh again for the 15 s cell).
  A push whose log says 'running it here' and waits over 3 min at blx04's host load: `ttp push --stop <marker>`, wait
  for `timeout 14 ssh -o BatchMode=yes -o ConnectTimeout=8 yyz2-d26u02 true`, start again. Never touch
  checks.load_guard. A failed check on the other host: no code change, note the test ids, `ttp notify` at normal.

- 10:27 EST 12-08: chain1488e submitted blx04 job 147 (arm on10t, land head 2cb1d70adf65, 600 s, preemptable); it waits behind jobs 144-146 in the line. Run 5665 handed off `waiting` on `probe1488e.sh 10s` (hand-off file `/home/smarton/fasth3/data/t1488/land/handoff-10s-device.json`).

## Run 5681 (10:43 EST 12-08 on): the 10 s cell is on ltx-rt; the 15 s land head's checks and device job run

- Woken by `probe1488e.sh 10s` (blx04 job 147 on land head 2cb1d70adf65: 15.13 / 15.13 / 15.42 s a call, clips
  byte-identical 3 of 3 with the first tested head's). Spec updates read: land only my two floor cells; the folded
  follow-up of task 1456's review (lean cuts on the Flash pipeline file) is task 1489's, not mine.
- `land1488.sh` started the push at 10:44 EST (marker `tt-project/state/pushes/t1488-20261208-154431-1954455.json`).
  It first waited at blx04's load gate (yyz2-d26u02 ssh 255 once), then took its checks to yyz2-d26u02 by itself.
- **10 s cell LANDED: `ttp push: pushed 2cb1d70adf6513be7f7c47df874d0a66f63bef3c to origin/ltx-rt`** (about 10:51 EST).
- `TTP_RESULT=$TTP_RUN_DIR/result.json bash tt-project/t1488/after1488.sh` run in this run: exit 10; the landed note,
  the note to sulphur (queued as b36a1c55b49955ab, 2089 characters) and the o569 progress are out
  (`data/t1488/land/landed-10s.sha`, `landed-10s.noted`, `sulphur-10s.noted`).
- 15 s cell: land head cd235c0fd4782d67149f15d01658c2e778b31334 = the tip 2cb1d70adf65 + the rung commit (8 added
  lines). Land worktree switched to branch `...--land15`. `ttp checks --target origin/ltx-rt --detach` started from
  this run (run dir 5681; recorded in `data/t1488/land/checks-15s.run` and `checks-15s.head`), ahead of the device
  verdict: blx04 job 152 (arm on15t, 600 s, preemptable, chain1488e) was running at 10:50 EST.
- **Exact next step**: `bash tt-project/t1488/land1488.sh` (15 s stage). With the checks passed and
  `data/t1488/land/tested-15s.sha` written by the chain's gate it starts the push: copy the hand-off file it names
  (its on_pass_cmd after1488.sh posts the notes, the o569 receipt and writes the done hand-off). A
  `tested-15s.diff` instead: a standard-tier run judges.

### Run 5681, later (11:10 EST 12-08): the tip moved under the 15 s land head, one more 600 s job

- blx04 job 152 (flashon15t, the 15 s land head cd235c0fd478, 600 s): completed, exit 0, 10:52 EST. 29.34 / 29.29 /
  29.33 s a call (mean 29.32, host load up to 73.2), frames and audio byte-identical 3 of 3 with the first tested
  head's clips (flashon15). `ttp checks --target origin/ltx-rt` passed on cd235c0fd478 (4 checks, run dir 5681).
- Before its push the ltx-rt tip moved to 5bcd3f6c3bd6: 7855d92e9333 (ErosMax's 3 + 1 first-and-last-frame job keeps
  its colour through the refine pass) and 5bcd3f6c3bd6 (the chroma trim's dither set-up) changed chroma_ramp.py,
  pipeline_minimax_h3.py and policy.py under my commit. land1488.sh re-picked the 15 s commit onto the tip
  (land head bb3645e89ac9, branch ...--land15, still 1 commit, 8 added lines) and exited 3: product code under it
  differs from the tested head, so the spec's one 600 s preemptable blx04 job runs on bb3645e89ac9 first.
- Started for bb3645e89ac9:
  - tree copy /home/smarton/fasth3/data/t1488/tree-bb3645e89ac9 (mktree1488.sh), build key 74d30a3909cd reused.
  - `tt-project/t1488/chain1488f.sh <H15> <H15>` (chain1488e.sh for one arm: on15u, label flashon15u, compared with
    flashon15), detached as `chain1488f` from run 5681; blx04 job 158 submitted 11:03 EST, third in line behind
    jobs 156 and 157 of other tasks. Its gate writes /home/smarton/fasth3/data/t1488/land/tested-15s.sha (pass) or
    tested-15s.diff. The cd235c0fd478 verdict files are kept as tested-15s.sha.cd235c0fd478 and row-15s.txt.cd235c0fd478.
  - `ttp checks --target origin/ltx-rt --detach` on bb3645e89ac9 (run dir 5681; checks-15s.run/.head updated).
  - root commit 12daea20264f holds chain1488f.sh and probe1488f.sh.
- Exact next step: once `bash tt-project/t1488/probe1488f.sh 15s` exits 0, run `bash tt-project/t1488/land1488.sh`.
  With tested-15s.sha = bb3645e89ac9 and the tip unchanged in product code it starts `ttp push --detach` and names
  the hand-off file to copy to $TTP_RUN_DIR/result.json (its on_pass_cmd after1488.sh posts the landed note, the
  note to sulphur, the o569 receipt and the done hand-off). Exit 3 again means the tip moved once more under the
  commit (task 1489's lean cuts touch the Flash pipeline file itself): then tell the coordinator rather than chase;
  the landing order of the two tasks is theirs to set.

## Run 5701 (11:18 EST 12-08 on): the 15 s cell's push is started

- Woken by `probe1488f.sh 15s`: blx04 job 158 on the exact land head bb3645e89ac9: 28.93 / 29.03 / 29.28 s a call
  (mean 29.08, host load up to 46.7), frames and audio byte-identical 3 of 3 with the first tested head's clips.
  `ttp checks --target origin/ltx-rt` passed on bb3645e89ac9 (4 checks on yyz2-d26u02, run dir 5681).
- origin/ltx-rt was still 5bcd3f6c3bd6 (the land head's parent). `land1488.sh` exit 0 at 11:19 EST: `ttp push
  --detach` of the 15 s cell, marker `tt-project/state/pushes/t1488-20261208-161913-4083944.json` (recorded in
  `data/t1488/land/push-15s.marker`); its checks spilled to yyz2-d26u02 by themselves.
- Exact next step: `ttp push --result <marker>`. Pushed: `TTP_RESULT=$TTP_RUN_DIR/result.json bash
  tt-project/t1488/after1488.sh` (landed note, note to sulphur, the o569 and o600 receipts, the done hand-off with
  the spec's gap, reconcile, conclusion and cells lines; root commits 8d9363d285a2 and 420f85678d60). Run 5701 handed
  off `waiting` (light) on `push-probe1488.sh` with after1488.sh as its on_pass_cmd, so this runs model-free. Its
  exit 3 (the push did not land, or the tip moved and product code under the landed commit differs from
  bb3645e89ac9): a standard run reads the push log; a moved tip is told to the coordinator, not chased.

## Run 5701, end (11:35 EST 12-08): the 15 s first + last cell is landed, the task's hand-off is `done`
- `ttp push` landed bb3645e89ac9773ff63a0e497a75f1374f98d0e2 on ltx-rt at 11:22 EST with no rebase (the device-tested
  head itself; 4 checks on yyz2-d26u02). after1488.sh ran by hand in this run (exit 0): landed note, the note to
  sulphur (queued as 58c1cfdbdff77ff7), the o569 and o600 receipts, the done hand-off in runs/5701/result.json.
- The hook then refused the hand-off: the spec's cells line has `floor-15s-text`. Added by hand, and to after1488.sh
  (root commit 64e856d58f79).
- Open, as a `continue:` follow-up in the hand-off: 15 s from text. Task 1474's rows: 28.08 -> 26.63 s a call, every
  picture line holds (hitch 1.835 / 1.789, background ratio 1.054). Not on: preset rung 111616 also serves 15 s first
  keyframe, which misses flicker and fur at frame 120 with the floor, and the block size is baked into a rung's
  trace. It needs the rung split by request kind (a second trace, or a Flash-only rung for text requests), its own
  rule addendum before clips, CPU tests, one 600 s blx04 job per arm block, review, its own push and sulphur note.
- Nothing of this task runs: no detached job, no broker job, no push.

# Task 1526 (run 5708, 2026-12-08): Flash, the 15 s from-text cell

State at 11:44 EST (after the 3rd compaction):
- Decided (step 1): Flash serves the 15 s from-text request (packed 109151) at a rung of its own, 109568,
  read only by requests without a keyframe (keyed by request type; coordinator item 2). 111616 and the
  15 s first keyframe stay as they are. At 109568 a core has 36 tiles, so the 12-tile block comes from
  the swept table; the floor rule itself changes nothing there. The flag MINIMAX_H3_AGMM_TABLE_FLOOR=0
  removes the rung (base clip at 111616).
- Rule first (step 2): /home/smarton/fasth3/private/flash/RULE-port-add-1526.txt, sha256
  3c77f27db4c0bf94970c24cf4180a2a3777fb8dc4fc259f857ef90dafa7e3436, written before any clip. Never rewrite.
  Arms: ON = head, OFF = head + flag 0, DENSE2 = OFF + rung 110592 (spread arm). Scenes: mo seeds
  44/42/43, sc1 (task 1525's cases1525.json) seeds 43/44/45. Gain line, picture lines, unchanged cells
  and serving cost are in the rule file.
- Land worktree: tt-project/worktrees/t1526-land, branch ttp/t1526-continue-flash-table-floor-for-the-15-s--land,
  off origin/ltx-rt bb3645e89ac9. No code committed yet.
- Coordinator updates acked: 11:31 (rule first, key by request type, background row on sc1, verdict,
  gap, review-notes commit of follow-up 15770 as its own landing), 11:35/11:39 (machine change 8160 is
  mine to close at hand-off; no jobs on yyz2-d35u08).
- Obligation o569: progress recorded once (rule file); receipt owed when the deliverable is checked.

Next steps, in order:
1. Code on the land branch: FLASH_TABLE_FLOOR_RUNGS keyed by request kind (first + last: 77824, 113664;
   text: 109568), _request_ladder gives each kind only its rungs; CPU tests in
   models/tt_dit/tests/models/minimax_h3/test_flash_minimax_h3.py that fail on the base.
2. Review-notes commit (own land branch): _table_floor_rungs returns () when not bucket_denoise; one
   _denoise pass-through test.
3. Rig in the project root tt-project/t1526/ (copies of t1488's driver/run/chain, own blx04-submit.sh
   from the template), tp-commit; device-lint; chain on the blx04 broker via ttp detach.
4. Rows per the rule, ttp checks --target origin/ltx-rt, ponytail lane, ttp push, landed note, gap row,
   sulphur note (sulphur keeps the off keys on Flash text requests until task 1525 has swim rows).

### Run 5708, state at 12:00 EST (5th compaction)
- Land worktree `tt-project/worktrees/t1526-land` (branch `ttp/t1526-continue-flash-table-floor-for-the-15-s--land`, base bb3645e89ac9).
- Review-notes commit R (follow-up 15770): Flash `_table_floor_rungs` returns () when `not self.bucket_denoise`; tests in
  `test_flash_minimax_h3.py`: `_built_base_pipeline()` sets `bucket_denoise = True`, two lines in `test_only_flash_reads_...`,
  new `test_a_request_s_keyframes_reach_the_rung_choice_and_the_floor_rows_each_fused_matmul` (38 lines). 33 pass on head;
  2 ids of `test_only_flash_reads_...` fail with the base Flash file; 10 one-line mutations each fail the new test.
  Not covered (needs a device): the forward call sites that hand the kwargs to the linears.
- Cell change (text rung 109568, `FLASH_TEXT_RUNGS`, keyed by request kind): `scratch/cell-1526.patch` (made against
  bb3645e89ac9; goes on top of R; `_own_rungs` must carry the `not pipeline.bucket_denoise` clause). Proven before:
  35 pass on head, 2 fail with the base Flash file.
- Block check: at rows 13696 (rung 109568) the swept table gives (4,6,16), (4,3,16), (6,8,8) with the floor on or off,
  the same as the floor blocks at 111616: the rung needs no floor row.
- blx04 is held for users until about 12:44 EST (coordinator 11:57 EST): CPU steps first, then waiting on
  `tt-project/harness/bin/fasth3-blx04-users-first >/dev/null 2>&1 || exit 1`.
- Next: commit R, re-apply the cell on R, commit; rig in `tt-project/t1526/` (copies of 1488's scripts); checks,
  ponytail and push of R; device chain when the box is free.

### Run 5708, state at 12:35 EST (8th compaction, hand-off `waiting` on the blx04 chain)

Done in this run (task 1526, cells `floor-15s-text` and `review-notes`):
- Rule first: `/home/smarton/fasth3/private/flash/RULE-port-add-1526.txt` (sha256 3c77f27d..., written 11:41 EST, never rewrite).
- Keying choice: by request type. Flash text requests get a rung of their own, 109568 (15 s text packs to 109151); rung
  111616 stays as served for 15 s first keyframe. No floor row is needed at 109568 (its table blocks are the same with
  the floor on or off).
- Code, two commits, neither is on origin/ltx-rt yet (tip f2edeb8e48a6):
  - R' a62d02ddad6136fc994622dde87e7c63ce4f727d (review-notes, follow-up 15770), worktree `tt-project/worktrees/t1526-land-r`,
    branch `ttp/t1526-continue-flash-table-floor-for-the-15-s--land-r`: `_table_floor_rungs` returns () when
    `not self.bucket_denoise`; one test that `_denoise` hands `keyframe_anchors` to the rung choice and the floor rows to
    each fused matmul. Flash file 2+/1-, test file 51+/1-.
  - C' 4c8f8bd1563f43a701639882bf735feb6bad7819 (the cell) on R', worktree `tt-project/worktrees/t1526-land`, branch
    `...--land`: `FLASH_TEXT_RUNGS = {("t2va", 4, 8): (109568,)}`, `_request_ladder(keyframe_anchors)`. R' + C' against
    the tip: Flash file 26+/9-, test file 58+/3- (84 added lines).
  - CPU tests on blx04's build (t1442-build): 33 passed on each head; with R's Flash file under the cell's tests 1 failed
    (`test_a_ladder_gains...[MiniMaxH3FlashPipeline-None-added0]`), 32 passed.
- `ttp checks --target origin/ltx-rt` on the first cell head 9e1ef4ea41aa failed on the spill host yyz2-d26u02: its older
  ttnn has no `matmul_math_fidelity` argument on `ttnn.SDPAProgramConfig`, so R's new test raised TypeError at
  `attention_minimax_h3.py:339`. Fix: the test patches `ttnn.SDPAProgramConfig` (R amended to a62d02ddad61, C to
  4c8f8bd1563f). The checks rerun on 4c8f8bd1563f was started detached (pid 4034328) and was still running at 12:33 EST:
  read it with `ttp checks --result /home/smarton/fasth3/tt-metal/tt-project/state/runs/5708`.
- Ponytail lane: first round pass on R (37ec0ad005b3), fail on C (9e1ef4ea41aa: a duplicate test); the test was deleted
  and its pin moved into the ladder test; second round pass on both exact heads. Verdict files are copied to
  `scratch/ponytail-<sha12>.json` (a later run has another run folder: copy the one for the head being pushed to
  `$TTP_RUN_DIR/ponytail.json`).
- Push of R' refused twice, nothing is pushed:
  - `ttp push --detach` (from t1526-land-r): "task #1526's spec does not ask it to land on origin/ltx-rt, and a plain
    `ttp push` from its own branch ... would. Publish ... with `ttp push --own --detach`; only if the spec does ask to
    land on the push branch, say so with `ttp push --land --detach`".
  - `ttp push --land --detach`: "`--land` needs a passed review of this exact commit (a62d02ddad) ... no passed review
    covers it. Commit, run `ttp checks` and hand off; the review lands the change".
  - A `missing-entry` note was sent (12:31 EST) and the plain push retried: same refusal. Left to the hand-off.
- Device rig, tp-committed as 7ef1a5b0859f on fasth3-opt: `tt-project/t1526/` (chain1526.sh, run1526.sh,
  drive_flash1526.py, gain1526.py, post1526.py, mktree1526.sh, blx04-submit.sh, cases1526.json). Data folder
  `/home/smarton/fasth3/data/t1526` (own 18 G kernel cache copy, tree-4c8f8bd1563f, tree-f2edeb8e48a6), ledger change
  8240 on blx04 (until task 1526 ends).
- The chain is running since 12:28 EST, detached (pid 364804), all jobs on blx04 through its broker, each preemptable
  and 570 s: `ttp detach chain1526 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1526/chain1526.sh
  4c8f8bd1563f f2edeb8e48a6`. At 12:28 EST it waits on sulphur's hold of blx04 (ends 12:44 EST at the latest).
  Jobs: OFF and ON blocks on `mo` (seeds 44, 42, 43) and `sc1` (43, 44, 45), the gain gate (`GAIN.txt`; on GAIN MISS
  the chain stops), the DENSE2 spread blocks, the unchanged cells on the head and on the base, the byte compare
  (`BYTES.txt`), then `/home/smarton/fasth3/data/t1526/RESULT.txt` with last line `CHAIN1526 DONE`.
  Wake probe: `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/5708/chain1526.rc`.
  Not verified before the launch: the driver on a device, whether 4 clips fit in 570 s, the chain end to end.
- Change 8160 (`/home/smarton/fasth3/data/t1488`, 31 GB) stays open: job 158's clip records there are the rule's
  reference for the UNCHANGED line. Undo and close it once BYTES.txt is read.

Next step (next run):
1. Read `chain1526.rc`, `tt-project/t1526/chain1526.log`, `/home/smarton/fasth3/data/t1526/{GAIN,BYTES,RESULT}.txt`.
   A failed job: its last 20 log lines and first error line before any cause.
2. GAIN MISS: no commit of the cell; say so with the numbers, land only R'. GAIN PASS: the rule's picture rows (first
   pass rows, RULE lines, bgstab on `sc1`, VBench through `fasth3-score`, audio rows, side-by-side pairs), the serving
   cost from the ON job (trace MB per device, warm clip seconds), `fasth3_ab.py table` with `--reconcile`.
3. Landing: R' first (checks pass, `scratch/ponytail-a62d02ddad61.json`), then C' (`scratch/ponytail-4c8f8bd1563f.json`),
   each with `ttp push --detach` from its land worktree once the guard takes it, `ttp note "landed: <sha> ..."`,
   `bin/fasth3-gap-row`, one note to sulphur per commit (it keeps the off keys on Flash text requests until task 1525
   has swim rows). If the tip moved under the tested head with product-code changes: one more device job on the rebased head.
4. Close change 8160 and 8240, `tp-commit` the chain's files in `tt-project/t1526/`, `ttp obligation receipt o569`.

Correction (12:29 EST): the clock times in the section above run about 4 minutes fast (the chain started 12:27 EST, the
missing-entry note went out about 12:27 EST). The checks rerun has ended: "4 check(s) passed on 4c8f8bd1563f"
(`state/runs/5708/checks.log`). Hand-off of run 5708: `waiting` on `chain1526.rc`.

## Run 5741 (12:30-13:32 EST 12-08): review-notes landed, the chain is in blx04's line, the after-reads are armed

Done this run:
- Review-notes commit landed alone: `ttp checks --target origin/ltx-rt` passed 4/4 on a62d02ddad61 (spill host
  yyz2-d26u02), then `ttp push --detach` from `tt-project/worktrees/t1526-land-r`:
  **48f9f6a47a132eb8f95c11758282dfad0ab946db is on origin/ltx-rt** (2ce6e4fc4156..48f9f6a47a13). `landed:` note
  written; note to sulphur queued (af471467a849d1fa: no action, keep the Flash keys incl. the off keys on text).
- blx04: sulphur's hold went at 13:12 EST; chain1526 (driver pid 364822, rc file `state/runs/5708/chain1526.rc`)
  submitted broker job 187 (off-mo), queued behind 5 other tenants' chains (t151x, t1525, t1489, t1460, sulphur).
  10 jobs of up to 570 s, one per round of the line: gate (4 jobs) likely about 16:15 EST, all 10 likely about
  18:30 EST, conservative 21:30 EST.
- New CPU-read scripts in the root's `tt-project/t1526/` (tp-commit ea81634d2c3e, 172b5f0ad07c on fasth3-opt):
  `qual1526.sh <ARM> <BASE>` (rule lines per seed and three-seed means, pairs), `audio1526.py` (LUFS, clipped share,
  noise floor), `after1526.sh` (gate: done marker + `GAIN PASS`; four pairs, AUDIO.txt, 18 mp4s, `fasth3-score
  --list`, VB.txt, AFTER.txt ending `AFTER1526 DONE`), `then1526.sh` (waits for the chain, reports each chain state
  line as progress for o569, then runs after1526.sh).
  Detached now: `then1526b`, rc `state/runs/5741/then1526b.rc`, log `state/runs/5741/then1526b.log`.
  The scripts were tested only on a small test root (`/home/smarton/fasth3/data/t1526/tmp/qtest`): not yet on real
  15 s clips, the real json `bucket` row, three-seed means or a real fasth3-score run. Not in them: pulse on moving
  clips (n/a), tolerated miss / 3x spread (read |OFF - DENSE2| from the `flashld` tables and the AGAINST lines),
  line 9 by eye, gain, bytes, serving cost.
- yyz2-d35u08 port (arm1526d.sh, stage1526d.sh, chain1526d.sh, telem1526d.py, d-*.sh, head.sha256): staged on the
  box (tree-4c8f8bd1563f 264 MB, tasks/t1526 92 K; six `check` runs ok) but NEVER started: the coordinator's lane
  note of 13:21 EST says timing rows stay on blx04, the hold lifted, and the link carries about 0.5 MB/s (no yuv
  fetch). Machine change #8250 (until task 1526), its undo removes both folders.
- Lane choice (my call, per the lane note): all rows stay on blx04. Moving only the two DENSE2 jobs would need OFF
  rendered again on the other box (both arms of a pair on one box) and the measures ported there; the four
  UNCHANGED jobs compare with task 1488's base clips on blx04.

Exact next step (the wake after `then1526b` ends):
1. `cat tt-project/t1526/chain1526.done; tail -5 tt-project/t1526/chain1526.log; cat /home/smarton/fasth3/data/t1526/{GAIN,BYTES,RESULT}.txt`
   and `tail -30 /home/smarton/fasth3/data/t1526/post/AFTER.txt`. A failed job: quote its last 20 log lines and its
   first error line before naming a cause.
2. GAIN MISS: no cell commit; say so with the numbers (rule's GAIN LINE), hand off done; undo #8250, close #8240/#8160
   or say why they stay.
3. GAIN PASS: judge by `/home/smarton/fasth3/private/flash/RULE-port-add-1526.txt` (never rewrite): QUAL tables
   under `/home/smarton/fasth3/data/t1526/post/`, AUDIO.txt, VB.txt, the side-by-side pairs, BYTES.txt (UNCHANGED
   line), serving cost (`post1526.py cost`), `fasth3_ab.py table ... --reconcile`. after1526.sh failed on real
   data: fix it and rerun (it skips what is there).
4. Land the cell alone: in `tt-project/worktrees/t1526-land` (head 4c8f8bd1563f, parent a62d02ddad61; ttp push
   rebases onto 48f9f6a47a13 itself) run `ttp checks --target origin/ltx-rt --detach`, then `ttp push --detach`.
   Compare product code of the device-tested tree with the rebased head (`git diff 4c8f8bd1563f <new> -- models
   ':!models/**/tests'` after the rebase; between f2edeb8e48a6 and 2ce6e4fc4156 only comments and tests changed);
   product code differs: one more preemptable blx04 job of at most 600 s on the rebased head first.
   Push guard refuses: quote its whole text in a note, hand off waiting, no other route.
5. After the landing: `ttp note "landed: <sha> ..."`, `bin/fasth3-gap-row`, one note to sulphur (the commit is on
   origin/ltx-rt; sulphur keeps the off keys on Flash text requests until task 1525 has swim rows),
   `ttp obligation receipt o569`, undo #8250, close #8240 and #8160 (after BYTES.txt is read) or say why they stay.

## Run 5857 (2026-12-08, from 17:50 EST): chain1526 read, GAIN PASS, the 5 s pair again, the judging

chain1526 ended 17:26 EST on blx04 (all jobs on blx04's broker): off-mo 187, on-mo 196, off-sc1 205, on-sc1 214,
ld-mo 221, ld-sc1 225, u15 229, b15 233 exit 0; u10 231 and b10 236 exit 6.

GAIN PASS (`/home/smarton/fasth3/data/t1526/GAIN.txt`, DENSE.txt, RECON.txt):
- tracking shot (mo, seeds 44/42/43): OFF (rung 111616) 28.114 / 27.912 / 27.994, mean 28.007 s; ON (rung 109568)
  26.180 / 26.128 / 26.090, mean 26.133 s; gain 1.874 s a call. sc1 (43/44/45): OFF 27.908, ON 26.162, gain 1.746 s.
  Dense spread: (a) 0.202 (b) 0.146 (c) 0.098 s. DENSE2 (rung 110592 as a plain rung): 26.301 (mo), 26.159 (sc1).
- Split (scratch/recon1526.py, three-seed means, mo): steady forward 4.285 -> 3.981 s (x 6: 25.712 -> 23.888,
  -1.824); set-up 0.090 -> 0.076; encoder 0.076 -> 0.067; denoise tail 0.024 -> 0.016; audio 0.073 -> 0.073; VAE
  1.909 -> 1.904; residue (between the marks and after the VAE's end) 0.123 -> 0.109; sum = call_s. sc1: forwards
  -1.801 of -1.746 (residue +0.046).
- Host load1 during OFF mo 62-77, during ON mo 41-43 (others' builds); OFF sc1 38-44 and ON sc1 50-51 give the same
  gain, so the load is not the gain.
- Gap: 26.13 s against the author's table 24.58 s: 1.55 s left; his branch on blx04 27.19 s: we are 1.06 s under.

Picture rows, ON against OFF (QUAL-flashon-*-vs-flashoff-*.txt; DENSE2 against OFF beside):
- first pass (decides nothing): mo PSNR 18.62 dB, latent PCC 0.848, audio cosine 0.963 (DENSE2: 18.81, 0.851,
  0.955); sc1 17.55 dB, 0.869, 0.987 (DENSE2: 18.38, 0.888, 0.983). ON is as far from OFF as a second dense arm.
- mo: line 1 flicker text 13.740/13.734, leaves 15.719/15.568 HOLD; line 3 held 0/0 HOLD; line 8 hitch 1.848/1.789,
  kept_min 0.116/0.091 HOLD; bgstab ratio_own mean 1.020 (posted).
- sc1: line 3 held 0/0 HOLD; BACKGROUND ROW ratio_own 0.965 / 0.992 / 1.110, mean 1.022 (<= 1.10), all valid, none
  outside, static share 0.925/0.926: HOLD.
- line 2 PULSE: n/a on both scenes: pulse1432.py's still mask (within 3 grey levels of frame 8 at every 24th frame)
  finds under 2000 still pixels on a text clip. Posted fixed windows, mo: 0.6586/0.5427 and 0.4189/0.2475 (per seed
  mixed: s44 ON lower in both, s42 ON higher in both, s43 ON lower in both; DENSE2 0.6039 and 0.2034); sc1:
  0.6184/0.6493 and 0.8297/0.7278 (DENSE2 0.7083 and 0.8351). An UNREAD line: to be told as such.
  Whole-frame read with the tool's own series()/region(): scratch/pulsefull1526.py ->
  `/home/smarton/fasth3/data/t1526/post/PULSE-FULL.txt` (posted; also mean Y/U/V and the largest mean-Y jump).
- AUDIO (post/AUDIO.txt): mo LUFS -46.70 against -46.43 (-0.27 LU), clipped 0 / 0, floor -0.45 dB; sc1 +0.27 LU,
  clipped 0 / 0, floor -0.13 dB: HOLD on both.
- line 9 by eye: stills from the pairs and frame-step videos in `/home/smarton/fasth3/data/t1526/post/look9/`
  (scratch/look1526.sh). Read: see below.
- VBENCH: 0 of 18 scored, no route (17:51 and 18:00 EST: `fasth3-exabox-conn up` rc 1, `fasth3-score-bean up` rc 75).

UNCHANGED (BYTES.txt of chain1526): 15 s first keyframe, 15 s first + last, 10 s first + last, 10 s text SAME head
against base; the OFF arm of 15 s text equals the base. The 5 s text row was not compared: jobs 231 and 236 rendered
the 5 s clip third in a process and the vocoder refused it on head and base alike (`RuntimeError: audio CCL is not
prepared for this decoder/shape; warm before capture`, vocoder_ltx.py:497): a rig ordering fault. Base of these jobs:
f2edeb8e48a6, the ltx-rt tip under the head; the rule names bb3645e89ac9, one commit under it (f2edeb8e48a6 drops
an output-type check of the chroma trims: 12 lines in pipeline_minimax_h3.py and policy.py).
chain1526b (`tt-project/t1526/chain1526b.sh`, made by scratch/mk1526b.py; root commit 950a3d1b8d7f) renders the 5 s
clip alone in its process on head and base: detached 18:05 EST, job 250 submitted 17:56 EST behind sulphur's 248 and
task 1543's 249. rc file `tt-project/state/runs/5857/chain1526b.rc`; it writes BYTES.txt again and RESULT-b.txt.

Serving cost: the new rung's trace 26.0 MB per device; the first 15 s text call of a process 49.85 s (job 196)
against 26.13 s warm.

### Run 5857, state at 18:06 EST (after the 3rd compaction)

- Time fix: chain1526b was detached about 17:55 EST (not 18:05); job 250 (u5, head) submitted 17:56 EST.
- Whole-frame pulse read (`post/PULSE-FULL.txt`, pulse1432.py's series()/region() on the frame less 16 px), three-seed
  means, amp in grey levels: mo OFF 0.4445, ON 0.4494 (+0.0050; DENSE2 -0.0122); sc1 OFF 0.5534, ON 0.5816
  (+0.0283; DENSE2 +0.0287). R 1.033/1.034 and 1.040/1.040. Mean Y/U/V ON - OFF: mo +0.07/+0.10/-0.10
  (DENSE2 +0.09/+0.11/-0.02); sc1 -0.44/+0.16/-0.16 (DENSE2 -0.22/-0.01/+0.04). Largest mean-Y frame jump: mo
  3.310 against 3.282 (DENSE2 3.597); sc1 0.635 against 0.625 (DENSE2 0.555). Read: ON's pulse differs from OFF by no
  more than the other dense rung does; line 2 stays "unread by its tool" (no still pixels), with these beside it.
- look1526 ended rc 0: 66 stills in `/home/smarton/fasth3/data/t1526/post/look9/` (pair-f*, steps-f*).
  scratch/look1526v.sh makes the full-size stacks (flashoff top, flashon below): `fasth3-cpu bash scratch/look1526v.sh`.
- ltx-rt moved: tip c7a9095bf2e8, 6 commits past a62d02ddad61 (the cell head's parent): cb18fe42d2c5 (a comment),
  2ce6e4fc4156 (device test warm-up), 48f9f6a47a13 (my review-notes cell), daba1be9758b (Flash builds no device time
  embedder: `if adaln_curve or temb_from_host` in transformer_minimax_h3.py), 1c36a9150127 (Flash 15 s first + last
  rung takes a ring SDPA chunk pair; adds `_table_floor_rows` in pipeline_minimax_h3_flash.py), c7a9095bf2e8 (a test).
  The rebase of 4c8f8bd1563f will touch the same lines as 1c36a9150127 (`_table_floor_rungs` / `agmm_table_floor_rows`):
  after it, compare the product code with the tested tree, and since daba1be9758b and 1c36a9150127 change what the
  Flash transformer builds, run one preemptable blx04 job of at most 600 s on the rebased head (15 s text seed 44, ON:
  same clip bytes as job 196's seed-44 clip, or the PSNR against it and the seconds) before the push.

Exact next step (run 5857 onward):
1. `fasth3-cpu bash scratch/look1526v.sh`, then the line 9 look over `post/look9/` (stacks, steps, seed-44 crop sheets):
   any seam, tile seam, banding, colour shift, ghost, flash or pulse in ON that OFF lacks.
2. chain1526b: `ttp detach --check tt-project/state/runs/5857/chain1526b.rc`; read `tt-project/t1526/chain1526b.results`,
   `/home/smarton/fasth3/data/t1526/RESULT-b.txt`, BYTES.txt (5 s text row SAME); tp-commit the chain's state files.
3. VBench: when `tt-project/harness/bin/fasth3-score-bean up` passes, `tt-project/t1526/after1526.sh` detached
   (`--idle-ok "waits on the scoring host"`), then VB.txt against the rule. No route: `waiting` on it.
4. Rebase the cell onto origin/ltx-rt in the land worktree (a new head), CPU tests, the device job of the line above,
   `ttp checks --target origin/ltx-rt --detach`, the review lane on the new head, `ttp push --detach`.
5. After the landing: `ttp note "landed: ..."`, `bin/fasth3-gap-row`, one note to sulphur (keeps the off keys on
   Flash text requests until task 1525 has swim rows), `ttp obligation receipt o569`, machine changes 8250, 8240, 8160.

## Run 5857, state at 18:12 EST (after the 4th compaction)

- Land worktree `tt-project/worktrees/t1526-land` rebased onto origin/ltx-rt c7a9095bf2e8: the cell's head is now
  **f56c19aae289a8a299d96a122e42496d850a76d0** (no conflict; the cell's diff is the same 26+/10- and 7+/2-). The tested
  head 4c8f8bd1563f is no longer the head to land.
- Product code of f56c19aae289 against the tested tree 4c8f8bd1563f: 6 files, 57+/43-, all from other tasks' commits
  that landed in between: daba1be9758b (Flash builds no device time embedder), 1c36a9150127 (the 15 s first + last
  rung, 14208 rows a device, takes its own SDPA chunk pair: changes the bytes of that one cell), 2ce6e4fc4156,
  cb18fe42d2c5, c7a9095bf2e8 (tests, comments) and my own 48f9f6a47a13.
- So the rebased head gets its own device rows: `tt-project/t1526/chain1526c.sh <f56c19aae289> <c7a9095bf2e8>`
  (made by `scratch/mk1526c.py` from chain1526b.sh; byte table `tt-project/t1526/bytes1526c.py` -> BYTES-c.txt;
  ends RESULT-c.txt with `CHAIN1526C DONE`). Six jobs of at most 600 s, preemptable, blx04 broker: ron (15 s text ON,
  warm + seeds 44/42/43, against job 196's clips), roff (off key, against job 187's), r15 (15 s first keyframe
  against job 229's; 15 s first + last against rb15), rb15 (new base, 15 s first + last), r10 (10 s first + last and
  10 s text against job 231's), r5 (5 s text alone, against chain1526b's u5).
- look1526 and look1526v ended rc 0: stills in `/home/smarton/fasth3/data/t1526/post/look9/` (pairs, steps, stacks).
- chain1526b: job 250 (u5, head) completed exit 0 at 18:07 EST; job 252 (b5, base) submitted 18:07 EST.

Exact next step:
1. `bash tt-project/t1526/mktree1526.sh f56c19aae289...` and `... c7a9095bf2e8`; tp-commit chain1526c.sh and
   bytes1526c.py; launch `ttp detach chain1526c --idle-ok "waits on the blx04 broker"` after chain1526b's rc is there.
2. Line 9 look: two subagents read the stacks, steps and crop sheets (OFF top, ON below).
3. On f56c19aae289: CPU tests of test_flash_minimax_h3.py, `ttp checks --target origin/ltx-rt --detach`, the review
   lane -> `$TTP_RUN_DIR/ponytail.json`.
4. VBench when a route is up (`fasth3-score-bean up`): `tt-project/t1526/after1526.sh`.
5. Then the verdict, `ttp push` from the land worktree, the landed note, the gap row, the note to sulphur.

## Run 5857, state at 18:24 EST (after the 5th compaction)

Done since 18:12 EST:
- chain1526b ended rc 0: jobs 250 (u5, head 4c8f8bd1563f) and 252 (b5, base f2edeb8e48a6), both on blx04, exit 0.
  `/home/smarton/fasth3/data/t1526/BYTES.txt`: `BYTES TOTAL: 6 of 6 SAME` (5 s text frames 4f8e51c51eb8 both,
  audio af9b3ac810b5 both, bucket 38912, call 24.564 | 24.593 s). UNCHANGED line complete on the tested head.
- LINE 9 by eye: HOLD on mo and on sc1 (two readers, 34 images each from `post/look9/` and the pair folders'
  `look/`). Nothing in ON that OFF lacks on any seed. Both arms: garbled sign and poster text, dash streaks on the
  stone wall (mo s42 f200 steps), reflections in shop glass. Limit: 7 pair frames and 3 step frames a seed; the
  PULSE-FULL maxYjump rows cover every frame.
- Rebased head f56c19aae289 (land worktree, on c7a9095bf2e8): CPU tests test_flash_minimax_h3.py 38 passed
  (`$TTP_RUN_DIR/out/clip-4.log`; env B = tt-project/worktrees/t1442-build). `ttp checks --target origin/ltx-rt`:
  4 checks passed on f56c19aae289 (`$TTP_RUN_DIR/checks.log`).
- Inline review (opus) on f56c19aae289: VERDICT pass, two nits (`scratch/ponytail-f56c19aae289.json`, copied to
  `$TTP_RUN_DIR/ponytail.json`): test file :523 does not pin last-only and held-first requests; the comment at
  pipeline_minimax_h3_flash.py:244 still says adopt adds only the table-floor rungs. Plan: f56c19aae289 stays as
  it is (the device chain runs on it); the nits go in a comment + test-only commit after the landing, or a follow-up.
- chain1526c launched 18:14 EST (root commit 17f93cf42c1d: chain1526c.sh, bytes1526c.py); job 255 (ron) submitted
  18:16 EST on blx04. Arms: ron, roff, r15, rb15, r10, r5. Ends with `/home/smarton/fasth3/data/t1526/BYTES-c.txt`
  and `RESULT-c.txt` (last line `CHAIN1526C DONE`); rc file `$TTP_RUN_DIR/chain1526c.rc`.
- Update 5861.8 (message id 4245): yyz2-d35u08 is off for all workloads; change 8250's folder there is removed by a
  clean-up task, not by me. Device jobs on blx04 only.
- VBench: no route (`fasth3-score-bean up` exit 75, exabox connection down). `post/VB.txt` 0 of 18. Never on blx04
  on my own.

Exact next steps:
1. When `$TTP_RUN_DIR/chain1526c.rc` is there: read `tt-project/t1526/chain1526c.results`, `RESULT-c.txt`,
   `BYTES-c.txt`. Expect SAME rows (or, if daba1be9758b changed bytes, read PSNR against the old clips and the
   ron/roff seconds at the exact head). tp-commit tracked state files in the root.
2. VBench when `tt-project/harness/bin/fasth3-score-bean up` or `fasth3-exabox-conn up` passes:
   `ttp detach --cores 4 after1526 --idle-ok "waits on the scoring host" -- bash tt-project/t1526/after1526.sh`,
   then `post/VB.txt` against the rule (ON three-seed mean not below OFF's per scene; tolerated miss |OFF - DENSE2|).
3. If every line allows and origin/ltx-rt is still c7a9095bf2e8 (else rebase): `ttp push --detach` from
   `tt-project/worktrees/t1526-land`; then the `landed:` note, `bin/fasth3-gap-row`, one note to sulphur, the
   o569 receipt, close changes 8240 and 8160.
4. The nits commit (comment + test only) or a follow-up for it.

## Run 5857, hand-off state at 18:32 EST (waiting)

- chain1526c job 255 (ron, blx04) running at 18:28 EST; its seeds 44 and 42 are already byte-identical to the
  tested head's ON clips (frames 3c9400f11261 / 7c460e0f28f9, audio and latent sha256 equal too; 26.269 and
  26.121 s against 26.18 and 26.128 s). So the tested head's picture rows carry over to f56c19aae289.
- Review nits: `scratch/nits-f56c19aae289.patch` (comment in adopt + two more request kinds pinned in the test;
  7+/4-). Applied in the land worktree, 38 passed, black clean, taken out again: the land worktree is clean at
  f56c19aae289. After the landing: `git apply` it there, commit, CPU tests, `ttp checks --target origin/ltx-rt`,
  `ttp push`.
- VBench: no route at all. Both Beanfield hosts are off (message id 4245), and
  `tt-project/harness/bin/fasth3-score-nodes.txt` lists no exabox node (of the eight allowed, five drained, b04u02 and
  b04u08 allocated, b05u08 idle but failed its chip pre-check on 12-07). The exabox connection itself is up.
  Watcher `vbwait1526` (detached, root commit b2ffa3422458: `tt-project/t1526/vbwait1526.sh`, and `after1526.sh` with
  `AFTER1526_VB_ONLY=1`): every 5 min it asks the two route probes and, when one passes, scores the 18 clips through
  fasth3-score; ends at `18 of 18` in `post/VB.txt` or after 20 h (exit 75). rc file `$TTP_RUN_DIR/vbwait1526.rc`.
  The coordinator alone may name the `--blx04` switch (18 clips x 3 fast dimensions, about 3 min a clip, 4 places).
- Wake probe: `tt-project/t1526/wake1526.sh` (root commit 15f7493b5101): exit 0 once chain1526c ended and (it
  failed, or BYTES-c is not 11 of 11 SAME, or the watcher ended).

At the wake:
1. `cat /home/smarton/fasth3/data/t1526/RESULT-c.txt | tail -20` (11 of 11 SAME expected; ron vs roff seconds at the
   exact head). A failed job: its last 20 log lines and first error line. tp-commit `tt-project/t1526/chain1526c.*`
   if tracked and changed (`tp-commit --check`).
2. `head -30 /home/smarton/fasth3/data/t1526/post/VB.txt`: per scene ON three-seed mean of subject_consistency,
   background_consistency, imaging_quality not below OFF's; tolerated miss |OFF - DENSE2|; beyond it item 6 (3x).
3. Verdict by RULE-port-add-1526.txt. Push: `git -C tt-project/worktrees/t1526-land fetch origin ltx-rt`; if the tip
   is still c7a9095bf2e8, `ttp push --detach` from the land worktree (ponytail.json for f56c19aae289 is in
   `scratch/`; copy it to the new `$TTP_RUN_DIR/ponytail.json`). If the tip moved: rebase, CPU tests, checks; a
   device re-run of `ron` only when the new commits touch Flash path product files.
4. After the landing: `ttp note "landed: <sha> ..."`; `bin/fasth3-gap-row` (row from `bin/fasth3-rows-owners.json`,
   saved 1.87 s); the note to sulphur (draft below); `ttp obligation receipt o569 "<evidence>"`; changes 8240 and 8160:
   run the undo and close, or say why they stay; 8250 is the clean-up task's. Then the nits commit.

Draft of the note to sulphur (fill the hash and the VBench row; under 4,000 characters):
"Commit <sha> is on origin/ltx-rt. Flash 15 s requests from text alone (no keyframe) at 1344x768 now run on a
padded length of their own, 109568, instead of 111616. Off key: MINIMAX_H3_AGMM_TABLE_FLOOR=0. On blx04, warm,
three-seed means: 26.13 s against 28.01 s (1.87 s saved; second scene 26.16 against 27.91 s). ON against OFF from
the same noise: PSNR 18.62 dB, latent PCC 0.848, audio cosine 0.963 on the tracking shot (two dense lengths differ
by as much: 18.81 dB, 0.851, 0.955); background row 1.02 against a limit of 1.10; side by side nothing in ON that
OFF lacks; audio level and clipping unchanged; VBench <row>. Not read by its tool: the pulse line (a text clip has no
still pixels); the whole-frame read beside it stays inside the dense spread. The other Flash cells (15 s first
keyframe, 15 s first + last, 10 s first + last, 10 s text, 5 s text) render byte-identical. Cost: one more 15 s trace,
26.0 MB a device; the first 15 s text call of a process takes 49.85 s. Please keep your off keys on Flash text
requests until task 1525 has its swim rows. [Authored by AI]"

## Run 5912, verdict at 20:25 EST 12-08: cell floor-15s-text NOT pushed (done)

- chain1526c ended 18:45 EST: `chain fail=0`, `BYTES TOTAL: 11 of 11 SAME` on the exact head f56c19aae289. ON
  26.269 / 26.121 / 26.093 s at 109568, OFF 28.110 / 27.942 / 27.992 s at 111616.
- VBench (18 of 18 through fasth3-score on yyz2-c31u02): table in `tt-project/t1526/VERDICT-1526.txt` (root commit
  3943e3225f8e; script `scratch/verdict1526.py`). subject_consistency, ON - OFF of the three-seed means: mo -0.0079
  against a dense spread of 0.0005, sc1 -0.0060 against 0.0010: both beyond 3 times the spread. mo imaging_quality
  -0.0018 against 0.0014 (within 3 times); sc1 background -0.0005 against 0.0168 (tolerated). The rest holds.
- By the rule's MISS BEYOND THE SPREAD line and the coordinator's item 6: nothing pushed; the six pairs (OFF left, ON
  right) and the per-seed table go to the user in the hand-off message. No note to sulphur, no gap row, no nits commit.
- blx04 hold of 20:16 EST: no job of this task was queued or running (chain ended 18:45 EST); note `HELD: none`.
- Machine changes: 8160 undone and closed (t1488 folder removed at 20:23 EST after its ten text records were copied
  to `/home/smarton/fasth3/data/t1526/post/t1488-records/`; no open task read it). 8240 edited: the t1526 folder
  stays for the user's read of the pairs, ends 2026-12-15 12:26 EST with auto-undo.
- ltx-rt moved to 891bd27dc747 (6 commits past c7a9095bf2e8, among them tt_metal kernel_prewarm and
  models/tt_dit/utils/cache.py).

Next step, only on the user's go (a follow-up task, not this one): rebase `tt-project/worktrees/t1526-land` onto
the tip, `fasth3-build --tree <head>`, CPU tests of test_flash_minimax_h3.py, `ttp checks --target origin/ltx-rt`,
ponytail lane on the new head, one blx04 block `ron` with the byte compare against
`/home/smarton/fasth3/data/t1526/out` (chain1526c.sh / bytes1526c.py), `ttp push`, `ttp note "landed: ..."`, the
sulphur note (draft above, VBench row from the verdict file), then `scratch/nits-f56c19aae289.patch`.

Run 5912, clean-up after the hand-off check: the spent one-shot generators scratch/mk1526b.py and
scratch/mk1526c.py are removed from the branch (their outputs are the tracked `tt-project/t1526/chain1526b.sh`,
`chain1526c.sh` and `bytes1526c.py`, which ran; their inputs have since changed, so they cannot run again).
They stay readable in history: `git show 5f1e9d2cb264:scratch/mk1526c.py`.
