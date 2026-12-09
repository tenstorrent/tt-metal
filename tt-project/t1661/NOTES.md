# Task 1661 notes (Flash balanced pins on the other first + last canvases)

State at 2026-12-09 11:36 EST (run 6329). Worktree: tt-project/worktrees/t1661.
Branches: task `ttp/t1661-flash-balanced-pins-on-the-other-first-l` (old notes, scratch/run_test.sh),
land `ttp/t1661-flash-balanced-pins-on-the-other-first-l-land` (one commit, head 1eb1396080251feec45323cae691683bd68bbffd).

## Done
- Cells warm-table-test + lean-tests (update 11:18 EST, items 1a and 1b): one commit 1eb139608025 on the land branch off
  origin/ltx-rt c1c2bd5c8ad3. test_trace_release_minimax_h3.py gate test walks 4 requests through `_denoise`
  (traced == [True, False, True, True]); with `state.warm_table = True` removed it fails
  ([True, False, False, True]). The two Flash balanced-pins tests are one; feedforward.py docstring reflowed.
  `ttp checks --target origin/ltx-rt`: 4 checks passed on 1eb139608025. Ponytail lane: pass on that head.
  Push started 11:34 EST: marker tt-project/state/pushes/t1661-20261209-163434-3991394.json
  (`ttp push --result <marker>`). After it lands: `ttp note "landed: <sha> ..."`.
- Cell serving-answer: sulphur note 656c1f82d69b4c04: Flash 10 s first + last is served at 768x1344 and at 1536x672;
  15 s 768x1344 first + last is refused at submit (their task 10035).

## Facts for the open cells
- Keys are (height, width). FLASH_BALANCED_RUNGS = {("t2va",4,8): (77824,)}, FLASH_BALANCED_CANVAS = (768, 1344).
- 10 s first + last rung by canvas: 1344x768 -> 77824 (pins), 1536x672 -> 77824 (table, gate off),
  768x1344 -> 82688 (no-floor rung since c1c2bd5c8ad3; table), 1024x768 / 768x1024 -> 61184, 768x768 -> 48896.
- BALANCED pins in agmm_config.py are keyed by layer (K, N), not rows: to_qkv (8,7,12), ff1 (8,6,16). Rows only say
  where they apply; rows with pins today {9728}. At 10336 rows (rung 82688) nothing needs building, but: not measured
  there; the gate has one canvas, so it needs a canvas per rung; 82688 is a base ladder rung (text and first-only
  clips reach it too), and the gate checks canvas only.
- Warm-up: `_warmup_on_init` (pipeline_minimax_h3.py:3413) warms every rung at 1344x768 (latent (48, 84)), so at rung
  77824 only the pins' programs are compiled; the first 1536x672 first + last request after load runs untraced once.
  Hook: `rung_requests` (forced request per rung) or one more request after `warmup`.
- PROOF hashes (/home/smarton/fasth3/data/t1633/post/PROOF-land2.txt): 1344x768 first+last 1130b80fcce284ad,
  text c126f1c4565da800, 1536x672 first+last 342f5af56f2cd30f, pins-off arm 2d24fdb520f8f854.
- Tests run with `$TTP_RUN_DIR/run_test.sh <ids>` (copy of scratch/run_test.sh on the task branch).

## Next steps
1. Report the push; `landed:` note; `ttp obligation progress o569`.
2. Cell cold-once-warmup (c): code in `_warmup_on_init` (only when `_balanced_pin_rows()` is not empty), CPU test,
   one device job on a READY lane (yyz2-d30u08 / yyz2-c21u08 / f201 after a broker read), 600 s at most:
   1536x672 f+l, 1344x768 f+l, 1536x672 again, text; hashes as above; own land commit after landing 1.
3. Cell pins-768x1344 (2): decide run or `not run (<why>)` with a follow-up.

## State at 11:46 EST 12-09 (run 6329, after the 5th compaction)
- Landing 1 is on ltx-rt: 1eb1396080251feec45323cae691683bd68bbffd (11:42 EST), `landed:` note posted, o569 progress recorded.
- 11:38 EST update: serving-answer settled (768x1344 and 1536x672 served). Cells left: cold-once-warmup, pins-1536x672,
  pins-768x1344, landing. Replies to sulphur: `ttp note --reply 656c1f82d69b4c04`. Budget 70.
- Finding: at 4x8 the preset has trace_denoise False (P:581-592, quad only); task 1633's lane proof ran untraced
  (setup.jsonl trace_denoise false, driver warmup=False). So the 20.98 s first 1536x672 call there is the compile of the
  table-pin programs, not a trace release. The warm-up change must cover both: compile (always) and capture (traced).
- 1633 drivers (read only): tt-project/worktrees/t1633/tt-project/t1633/ {proof1633.sh, chain1633.sh, job1633.sh,
  drive_flash1633.py, stageland1633.sh, canvaschain1633.sh, fetch1633.sh, check1633land.py, land1633.sh}. Lanes used:
  yyz2-d30u08, yyz2-c21u08 (T=/mnt/raid/smarton/fasth3-<suffix>, build-a29b7b89691c, venv there). job budget 150..570 s.
  drive_flash1633.py skips a repeated token (l.789) and builds the pipeline with warmup=False.
- Next: (c) on a new land branch off origin/ltx-rt (design in the section above: _table_key_request, one more forced
  request per pinned rung in _warm_denoise_buckets, one more capture in _capture_denoise), CPU test, device job on a lane
  with a t1661 copy of the driver (warmup on, repeat token allowed), then checks, ponytail, push.

## State at 11:52 EST (run 6329, after the 6th compaction)

Done: landing 1 = 1eb1396080251feec45323cae691683bd68bbffd on ltx-rt (test cell + lean tests). Serving answer settled
(sulphur note 656c1f82d69b4c04: 10 s first + last served at 768x1344 and 1536x672).

Updates in force: 11:18 (cold-once-warmup, freeze), 11:38 (two pins cells, rule first, per-seed lines, lanes only
yyz2-d30u08 / yyz2-c21u08 / f201 after its reads), 11:48 (follow-up 17657: three lean cuts in my next landing that
touches the Flash file; no second note for 1eb139608025; move the serve line at my next landing, backup .bak-1209l).

Finding: trace_denoise is a quad-only preset (P:354, P:581-592). FLASH_BALANCED_RUNGS is keyed ("t2va", 4, 8) only,
so by default no denoise trace exists where the gate is live; 1633's 20.98 s first 1536x672 call against 15.69 s is
compile time (table-pin programs at rung 77824 + that canvas's first VAE encode/decode), not a trace release.

Design for cold-once-warmup (B), not yet written when this was saved:
- P: `_table_key_request(rung, request) -> dict | None` (base: None). `_warm_denoise_buckets`: after
  `fitted[rung] = request`, if the table request is not None and not `self._buckets[rung].warm_table`:
  `_run_forced_fit(rung, prompt, table, shrink=True)`. `_capture_denoise`: after the rung's own capture, the same
  request again when `not self._rung_captured(rung, rows_pins=False)`. `_rung_captured(rung, rows_pins=True)` adds
  `key[-1] == rows_pins`.
- F: `FLASH_TABLE_CANVAS = (672, 1536)`; override returns `dict(request, height=672, width=1536)` unless
  `_balanced_pins_at(rung, latent canvas)`.
- Second commit: the three lean cuts of follow-up 17657.

Device proof plan (lanes, <= 570 s a job, under `ttp lock <lane>`): t1661 copy of 1633's driver with pipeline warm-up
on; job A: 1536x672 f+l, 1344x768 f+l, 1536x672 again, text (hashes 342f5af56f2cd30f / 1130b80fcce284ad /
342f5af56f2cd30f / c126f1c4565da800 from /home/smarton/fasth3/data/t1633/post/PROOF-land2.txt); job B: 768x1344 f+l
twice at rung 82688 (is the first one slower in denoise?).

Pins cells: rule file first (tp-commit before any clip), arms MINIMAX_H3_AGMM_MODE=balanced against accurate, seeds
44, 42, 43, both arms in one job on one box, load on each seconds row; 1633's recipe: canvaschain1633.sh,
proof1633.sh, qual1633.sh (its picture rows run on blx04: under the freeze they need a lane host or yyz2-c31u02).
1536x672 seed 44 already misses (flicker 0.146 / 0.137, background 1.184) in
/home/smarton/fasth3/data/t1633/post/QUAL-fl1633c-vs-fl1633co-c1536x672.txt.

Next step: write (B) + its CPU test on the land branch (worktree t1661, at 1eb139608025), then the lean cuts.

## State at 11:59 EST (run 6329, after the 7th compaction)
- Land branch `ttp/t1661-flash-balanced-pins-on-the-other-first-l-land` (worktree t1661) head 68a82269c1e7, on ltx-rt tip 1eb139608025:
  - 7533114d221e: cold-once-warmup. `_table_key_request` (base None; Flash: the request at FLASH_TABLE_CANVAS 1536x672 when
    the rung is in `_balanced_pin_rows()`), run in `_warm_denoise_buckets` and `_capture_denoise`; `_rung_captured(rung, rows_pins)`.
    CPU test `test_warmup_runs_a_balanced_pins_rung_on_the_table_canvas_too` passes; mutation proof: each of the three
    conditions removed makes it fail.
  - 68a82269c1e7: follow-up 17657's three lean cuts (`_pixels` helper, one-line vsa_geometry, comment).
  - T + test_trace_release: 74 passed. Diff to ltx-rt: 69 added lines.
- Finding: `trace_denoise` is a quad-only preset; at 4x8 no denoise trace exists by default, so 1633's 20.98 s first
  1536x672 call (15.69 s after) is compile time, not a trace release. The device proof checks time and hashes, not "traced".
- Next: t1661 driver copy of 1633's drive_flash1633.py (pipeline warm-up on, repeated token allowed, rung 82688 for
  -c768x1344), stage 68a82269c1e7 on a free lane, job A (1536x672 f+l, 1344x768 f+l, 1536x672 again, text) and job B
  (768x1344 f+l twice), each <= 570 s under the lane lock, detached. Then checks, ponytail on the exact head, `ttp push --detach`,
  landed note, reply to sulphur 656c1f82d69b4c04, serve line. Pins cells (rule first) not started.

## State at 12:12 EST (run 6329, hand-off `waiting` on the device proof)

Land branch `ttp/t1661-flash-balanced-pins-on-the-other-first-l-land`, head 68a82269c1e7 (7533114d221e warm-up change + CPU
test, 68a82269c1e7 three lean cuts of follow-up 17657), on top of ltx-rt tip 1eb139608025. Not pushed. 69 added lines.

Device proof running: detached `t1661-proof` (log and rc in tt-project/state/runs/6329/t1661-proof.{log,rc}), lane
yyz2-d30u08, tree-68a82269c1e7 staged there (cp of tree-c1c2bd5c8ad3 + the 5 changed files, sha256 checked), build a29b7b89691c.
Driver set here: drive_flash1661.py (1633's driver + `T1661_WARM_RUNGS`: the tree's own `_warmup_on_init()` with the ladder
narrowed to those rungs, a full 4x8 ladder warm-up does not fit 570 s; `T1661_TRACE=1`: `trace_denoise=True`; `-r2` repeat
token; rung 82688 allowed for 768x1344; a `T1661 ...` log line after warm-up and after each clip with `warm`/`warm_table`
per rung and each trace key), job1661.sh, proof1661.sh. Records come back to /home/smarton/fasth3/data/t1661/out/<label>/.
- process 1, label fl1661w (default path, untraced, started 12:10:29 EST, budget 560): 1536x672 f+l, 1344x768 f+l,
  1536x672 again (-r2), text, 768x1344 f+l, 768x1344 again (-r2); warm rungs 73728,77824,82688.
- process 2, label fl1661t (`T1661_TRACE=1`, budget 570): the first four clips; warm rungs 73728,77824.

Judge (next run):
1. `grep -a "PROC\|PROOF_END" <log>`; `grep -a "T1661 " /home/smarton/fasth3/data/t1661/out/fl1661w/run.log | cut -c1-600`;
   records `<out>/<label>/<label>-<token>.json`: `frames_sha256`, `bucket`, `call_s`, `tree`.
2. Pass, process 1: frames_sha256 prefix 342f5af56f2cd30f (1536x672, both renders), 1130b80fcce284ad (1344x768),
   c126f1c4565da800 (text) as in /home/smarton/fasth3/data/t1633/post/PROOF-land2.txt (tree a3bcb6465a02); the first
   1536x672 call_s about equal to its -r2 (task 1633: 20.98 s cold against 15.69 s); the warm-up line shows
   `"warm": {"77824": [true, true], ...}`. 768x1344 (rung 82688): first call against -r2; by code this rung has one key
   for every canvas (`_balanced_pins_at` is True where the rung has no pin rows), so a slower first call there is that
   canvas's VAE compile only (the job env skips the decode warms), not a trace or pins matter.
   Caveat: commit 1eb139608025 (landed, mine) touched models/tt_dit/layers/feedforward.py (7 lines); if every hash differs
   from PROOF-land2 the same way in both processes, render the 1344x768 clip on a tree at 1eb139608025 before blaming
   the warm-up change.
3. Process 2: rc 6 with first error "T1661: trace_denoise asked for, and off on this mesh (not coresident)" means no
   denoise trace exists at 4x8 at all (P:354 `trace = (...) and coresident`): the update's "every clip traced" has no
   object there, and the change's capture half matters on quad only. Else: after warm-up the keys at 77824 with last
   element True and False are both captured, the set does not change through the clips, no trace-region error.
4. Then: `ttp checks --target origin/ltx-rt`; ponytail lane (opus subagent, SKILL.md of tt-ponytail-review) on the exact
   head -> $TTP_RUN_DIR/ponytail.json; `ttp push --detach` from the land branch; `ttp note "landed: <full sha> ..."`;
   `ttp note --reply 656c1f82d69b4c04 "... [Authored by AI]"` (ask whether sulphur passes trace_denoise at 4x8); serve
   line 1 of /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt (backup .bak-1209l) + `fasth3-serve-stale`;
   `ttp obligation progress o569`.
5. Pins cells (pins-1536x672, pins-768x1344): not started. Rule file first (tp-commit before any clip), 1633's lines per
   seed 44, 42, 43, arms `MINIMAX_H3_AGMM_MODE=balanced` vs `accurate` in one job on one box. 1536x672 seed 44 already
   misses flicker (0.146 vs 0.137) and background (1.184 > 1.100) in task 1633's pair: it goes to the coordinator as a
   proposal, not a landing. 768x1344 needs 82688 in FLASH_BALANCED_RUNGS and a per-rung canvas in the gate.

## State at 13:10 EST 12-09 (run 6346)

Done:
- Land branch `ttp/t1661-flash-balanced-pins-on-the-other-first-l-land`, head 29a433ebbce3405096053c245a1bf10792c8193a, on
  ltx-rt 1eb139608025, unpushed, 57 added lines: 3a084779e890 (warm-up compiles the balanced pins rung at 1536x672 too) and
  29a433ebbce3 (follow-up 17657's lean cuts). `ttp checks --target origin/ltx-rt`: 4 passed (run 6346 checks.log). Review lane:
  pass on that head (run 6346 ponytail.json), one nit: the comment at pipeline_minimax_h3_flash.py:50-51 is stale since
  c1c2bd5c8ad3 (fix in the next commit that touches the file).
- Tree 29a433ebbce3 staged on yyz2-c21u08 (whole-tree hash ff54245a94d37ff0); the chain stages yyz2-d30u08 itself.
- Rule files of the two pins cells, written before their jobs: RULE-1661-c768x1344.txt, RULE-1661-c1536x672.txt
  (tp-commit f31c7899e949). Every line per seed (44, 42, 43).
- Proof 2 (t1661-proof2, c21u08, 12:54 EST) failed for a driver reason: `_warmup_on_init`'s prompt encoder warm (355 lengths,
  1-2 s each) ate the 570 s; no clip. Driver now leaves that warm out (a1488efb4155). The ssh route to c21u08 also dropped at
  12:58 EST and Quad task 15537 took the lane for a whole run from 12:59 EST.

Running: `t1661-chain3` (chain1661.sh c3 29a433ebbce3), detached from /home/smarton/fasth3/data/t1661, log and rc in run 6346's
folder, state file /home/smarton/fasth3/data/t1661/chain-c3.state (a relaunch with tag c3 skips DONE jobs). Jobs, each one
take of one lane's lock, on the lane free first (yyz2-c21u08 or yyz2-d30u08):
- warm   570 s fl1661w3: _warmup_on_init on rungs 73728,77824, then 1536x672, 1344x768, 1536x672-r2, text (seed 44)
- warm82 420 s fl1661p3: _warmup_on_init on rung 82688, then 768x1344 and 768x1344-r2
- c768   285+285 s: fl1661tp (B, pins as served) and fl1661bp (BAL, MINIMAX_H3_AGMM_MODE=balanced), w44, 44, 42, 43 at 768x1344
- c1536  285+285 s: fl1661tw (B) and fl1661bw (BAL), the same at 1536x672
Records come to /home/smarton/fasth3/data/t1661/out/<label>/ (results.jsonl: call_s, step_t, marks, frames_sha256,
noise_sha256, pins, host.load1); clips and frames stay on the lane under out/<label>/.

Judge (next step):
1. warm: frames_sha256 prefixes 342f5af56f2cd30f (1536x672, both renders), 1130b80fcce284ad (1344x768), c126f1c4565da800
   (text), from /home/smarton/fasth3/data/t1633/post/PROOF-land2.txt. Cold-once: step_t of the first 1536x672 clip against its
   -r2 (before the change: call 20.98 s then 15.69 s); call_s of the first clip also holds its prompt length's compile.
   warm82: the same pair at 768x1344; say whether it is once-slow.
   Pass: `ttp push --detach` from the land branch (ltx-rt still 1eb139608025?), `ttp note "landed: <sha> ..."`, reply to
   sulphur's note 656c1f82d69b4c04, serve file line 1 (backup .bak-1209l) and fasth3-serve-stale, obligation progress.
2. Pairs: the B seed-44 clip of each pair equals its twin (c1536: 342f5af56f2cd30f; c768: fl1661p3's clip); noise_sha256
   equal per seed; BAL's `pins` show class_pin true at this rung's rows; seconds per seed from call_s (first clip of each
   arm dropped) with host.load1; then the picture rows per the rule files on the lane host at nice 19 or yyz2-c31u02
   (never on blx04; templates: t1656 rowslane1656.sh / qual1656.sh, t1633 qual1633.sh), VBench through fasth3-score, and
   pairs (table pins left, balanced right, about 1280 px). A canvas lands only if every line holds on each seed (gate +
   test row, device run on the landing head, checks, review lane, push); else rows and pairs go to the coordinator.

## State at 13:25 EST 12-09 (run 6346, after its 5th compaction)
Done since 13:10 EST:
- Coordinator's 13:12 EST update taken: yyz2-c21u08 is out (Quad's tray test, about 4 h from 13:00 EST): chain
  default is yyz2-d30u08 only. No device job of this task has run yet today on either lane.
- Stop path of commit 610bb9728a6a ported into `job1661.sh` and `drive_flash1661.py` (recipe
  `tt-project/t1658/PORT-STOPPATH.md`, tool `port1658.py`; driver hunk 2 by hand since my test calls `_run_plan`;
  the body got `say() { job_say "$@"; }`). Dry check `dry1661.sh 1612` (a copy of t1649's with my paths), run through
  fasth3-cpu: static and cases A B C D E G ok; case F (150 s) result in `state/runs/6346/t1661-dry3.log`.
- Both pins arms now run in ONE process (coordinator: one model load a job). Tasks file `t1661-arms.env`
  (`T1661_BAL_RUNGS=77824,82688`): the driver sets `FLASH_BALANCED_RUNGS` to those rungs before the load; a clip
  token with `-b` holds `_balanced_pins_at` on for that clip, others keep the tree's gate. Records carry `bal`,
  `bal_rungs` and `pins_clip` (that clip's own pins). Both rule files amended at 13:20 EST, before any clip: B counts
  only if its seed-44 clip is bytes-equal to an unpatched process's clip (1536x672: 342f5af56f2cd30f; 768x1344: the
  warm job's clip); BAL counts only if `pins_clip` shows class pins at 10336 (768x1344) or 9728 (1536x672) rows.
- `stage1661.sh` puts the pair under `t1661/new/` on the lane; the chain moves it into place under the lane's lock
  and job lock. Tasks files now: `t1661-warm.env` (warm rungs 73728,77824,82688), `t1661-arms.env`.
- Chain jobs (two loads in all): `warm` 570 s label fl1661w5: 1536x672, 1344x768, 1536x672 -r2, text, 768x1344,
  768x1344 -r2; `pins` 570 s label fl1661a5: per canvas wB, wBAL, B 44 42 43, BAL 44 42 43 (768x1344 then 1536x672).
Next step: launch from /home/smarton/fasth3/data/t1661:
  `ttp detach t1661-chain5 --idle-ok "waits on the yyz2-d30u08 lock and its 570 s jobs" --results 'out/fl1661*/results.jsonl' -- /home/smarton/fasth3/tt-metal/tt-project/t1661/chain1661.sh c5 29a433ebbce3`
then hand off `waiting` on its rc file. On wake: the first job's flash.log must show `T1205 gate: no stop, the device
opens next`, `T1205 body ends: the fixture closes the device`, `1 passed`. Judge the proof (hashes 342f5af56f2cd30f
both 1536x672 renders, 1130b80fcce284ad, c126f1c4565da800; step_t of the first 1536x672 clip against its -r2; same
for 768x1344), land 29a433ebbce3 with `ttp push --detach` if it passes; then the pairs by the rule files.

## State at 13:37 EST 12-09 (run 6346, after its 6th compaction)

- Chain `t1661-chain5` (tag c5, 13:23 EST) ended at 13:24 EST with `CHAIN_END no lane staged`, rc 3, no clip: the
  stage hash differed because the lane's `tree-c1c2bd5c8ad3` carries a file `BUILD` (it names build a29b7b89691c, the
  one job1661.sh uses). `stage1661.sh` now leaves `./BUILD` out of the hash (commit de55248fc4a5). A second try failed
  once on the shared ssh connection (`Session open refused by peer`, too many sessions at once), the third staged:
  `STAGED tree-29a433ebbce3 29a433ebbce3 tree=ff54245a94d37ff0` at 13:35 EST.
- Chain `t1661-chain6` launched 13:36 EST from `/home/smarton/fasth3/data/t1661` (tag c6, `--retry 2 --retry-rc 3`):
  `chain1661.sh c6 29a433ebbce3`, lane yyz2-d30u08 only (yyz2-c21u08 is out until the coordinator says it is back),
  each take queues with `ttp lock --timeout 900`, up to 12 rounds. Jobs: `warm` (label fl1661w5, proof of the warm-up
  change and the 768x1344 first-request check) and `pins` (label fl1661a5, both canvases, both arms, one process).
  State file `/home/smarton/fasth3/data/t1661/chain-c6.state`, log `$TTP_RUN_DIR/t1661-chain6.log` (run 6346),
  records fetched to `/home/smarton/fasth3/data/t1661/out/<label>/results.jsonl`.
  Wake check: `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/6346/t1661-chain6.rc`.
- Judge: `python3 -I tt-project/t1661/judge1661.py /home/smarton/fasth3/data/t1661/out fl1661w5 fl1661a5` prints the
  proof rows (hash beside PROOF-land2.txt, set-up and forward seconds, first request beside its `-r2`) and the pins
  rows per canvas and seed (B beside BAL, load1, twin check, class pins at the rung's rows). Not yet run on records.
- f201 was not ported (its body runs a fixed driver, not mine); picture-only jobs stay on yyz2-d30u08.
- Next wake, in order: (1) first job's log on the lane (`$T/jobs/c6-warm-1-s0/flash.log`) must show `T1205 gate: no
  stop, the device opens next`, `T1205 body ends: the fixture closes the device`, `1 passed`; (2) run the judge; proof
  passes (three hashes equal, 1536x672 first request no slower than its `-r2` beyond noise) -> `ttp push --detach` of
  29a433ebbce3 (checks.log and ponytail.json of run 6346 are on that head; a new run must redo both), landed note with
  the full sha, reply to sulphur's note 656c1f82d69b4c04, serve file line 1 (backup `.bak-1209l`) + fasth3-serve-stale;
  (3) pins by the two rule files: picture rows off blx04, VBench through fasth3-score, pair videos table left /
  balanced right; a canvas lands only if every line holds on each seed, else rows and pairs go to the coordinator.

## State at 14:06 EST 12-09 (run 6346, hand-off)

Landed: 29a433ebbce3405096053c245a1bf10792c8193a on ltx-rt (warm-up compiles the balanced pins rung at 1536x672 too),
pushed 14:03 EST. Landed note sent, sulphur told (reply 5c280fb82208f7cf to 656c1f82d69b4c04), serve file line 1 moved
(backup .bak-1209l), fasth3-serve-stale run, o569 progress sent.

Proof job c6-warm-1-s0 (yyz2-d30u08, tree 29a433ebbce3, label fl1661w5, load1 4.8-5.6): passes.
- 1536x672 first request after warm-up: 342f5af56f2cd30f equal; call 29.27 s (audio 13.00 s: first clip of the process,
  not canvas-specific), set-up 0.26, denoise 13.51, vae 1.49 (1633's once-slow clip: vae 6.67).
- 1344x768: 1130b80fcce284ad equal, 15.38 s. 1536x672 again: equal, 16.06 s. text: c126f1c4565da800 equal, 14.96 s.
- 768x1344 first 18.55 s, again 17.97 s (same hash b0ddc581d48fd283): no once-slow first request.

Pins job c6-pins-1-s0 (yyz2-d30u08, one process, 303 s, rc 0, label fl1661a5), seeds 44/42/43, B = as served, BAL = balanced:
- 768x1344: B call 18.22/17.74/17.51, denoise 14.79/14.86/14.87, load1 100/111/101; BAL call 17.14/16.98/16.96,
  denoise 14.63/14.49/14.48, load1 78/63/47. Forward 2.44-2.457 against 2.397-2.399.
- 1536x672: B call 15.71/15.40/15.30, denoise 13.54/13.59/13.54, load1 35/34/29; BAL call 14.90/14.90/14.89,
  denoise 13.10/13.10/13.09, load1 23/18/16. Forward 2.234-2.237 against 2.159-2.163.
- Host load fell during the job (B blocks under more load): trust the denoise and forward rows, not the call gain.
- The two untimed -b clips left no record: BAL's seed 44 was that arm's first clip on each canvas (rule's untimed
  clip per arm not met for BAL; a bias against BAL).
- judge1661.py's "B RAN CLASS PINS" note is a false alarm: class_pin is true in both arms; the arms differ by entry
  kind (BAL carries matmul_config). B twin ok on seed 44 on both canvases.

Rule amendment 13:20 EST; first clip of either pins cell rendered after 13:36 EST: the amended rules stand.

Running: detached chain t1661-qchain (run 6346; log and rc in that run folder): port/qchain1661.sh =
fetch1661.sh push, then per canvas check, run (again on 7 or 75), get. Scripts are untested; the stop verb's pattern
kill was removed. Results: /home/smarton/fasth3/data/t1661/post/fl1661a5/QUAL-bal-vs-tab-<canvas>.txt, look/*-pair.mp4.

Next wake: read the chain's rc and log (fix and rerun the failing step if it broke); read both QUAL files per seed
against RULE-1661-<canvas>.txt; VBench through fasth3-score on the raw exports (get <canvas> all); look at the pairs.
A canvas with every line held on each seed: gate + test row (768x1344: add 82688 with its own canvas), device run on
the landing head, ttp checks --target origin/ltx-rt, review lane, ttp push --detach, landed note, fasth3-gap-row,
sulphur reply. A canvas that misses: rows and pairs to the coordinator as a proposal. Also fix the stale comment at
pipeline_minimax_h3_flash.py:50-51.

## State at 14:30 EST 12-09 (run 6370, hand-off: done)
Chain t1661-qchain ended rc 0 (14:16 EST). Both pins cells are judged by their rule: a line misses on a seed on both
canvases, so nothing lands for the pins; 768x1344 (rung 82688) and 1536x672 (rung 77824) keep the table pins.
- Tables: /home/smarton/fasth3/data/t1661/post/fl1661a5/QUAL-bal-vs-tab-c768x1344.txt, QUAL-bal-vs-tab-c1536x672.txt.
  Pairs (table pins left, balanced right, 1280 px wide): .../bal-vs-tab-c<canvas>/look/ex4s-n243-fx-e-s{44,42,43}-pair.mp4.
- 768x1344 misses: flicker static_text s44 (8.210 against 6.697), held frames s42 s43, fur f8 s42, f24 all, f120 s43,
  thin lines eyes s42 s43, luma f120 s43, background s43 (1.108). Holds: pulse, leaves flicker, last frame, frame 0.
- 1536x672 misses: flicker static_text s42, leaves s44, pulse s42 s43, held frames s42 (9.0 against 0.0), fur f24 s43,
  background s44 (1.184, the same as task 1633's seed-44 pair). Holds: thin lines, luma, last frame, frame 0.
- 3-seed means are level and misses go both ways: the arms are different clips (frames PCC 0.91-0.94), part is scatter.
  The rule is per seed, so it is a miss all the same. VBench not read (rule: only when every line above holds).
- Seconds (job c6-pins-1-s0, one process, tree 29a433ebbce3): 768x1344 table 18.22 / 17.74 / 17.51 s (load1 100 /
  111 / 101), balanced 17.14 / 16.98 / 16.96 s (load1 78 / 63 / 47); 1536x672 table 15.71 / 15.40 / 15.30 s (load1
  35 / 34 / 29), balanced 14.90 / 14.90 / 14.89 s (load1 23 / 18 / 16). Load fell through the job: the sound gain is
  the denoise stage, 0.16-0.39 s at 768x1344 and 0.45 s at 1536x672.
- Rule files: committed 12:59 EST, JOB section amended 13:20 EST (thresholds unchanged), first clip rendered about
  13:40 EST, tables and pairs first opened 14:07-14:16 EST.
- Pins are keyed by the rung's row count per device (rung // sp_factor) plus the canvas in pixels: the exact-length
  768x1344 clip (74592 rows) would need pin rows and an A/B of its own.
- Sent: FIRST note, proposal note, reply to sulphur's 656c1f82d69b4c04 (ce637204ee0b8916). Serve line 29a433ebbce3,
  stale check clean. Lane files on yyz2-d30u08: change ledger entry 8753 (expires in 7 days).
- Left for the next commit that touches pipeline_minimax_h3_flash.py: the comment at lines 48-51 is stale (it says
  768x1344 packs to the same rung and was not rendered; it packs to 82688 and was rendered, both canvases missed on
  3 seeds). No comment-only landing was made for it.
