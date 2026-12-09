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
