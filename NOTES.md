# Task 1717 notes (audio ref cut 3)

State at 15:00 PST 12-12 (run 6690, ends about 16:17 PST). Head: notes only on top of d9649bb06011 (ltx-rt at dispatch).
No code change, no device job, no FIRST table yet.

## Box finding (why no measure-first job ran yet)
- Update 14:38 PST: jobs go to om-f3-gbh02 through its broker; blx04 takes no new job.
- om-f3-gbh02 lane /mnt/sulphur/fasth3 (read 14:52 PST): only `job1599.sh flash` (Flash proof plan), no transformer_ref,
  no lightx2v-h3-turbo adapters, tree-ba296b215de6 + build-f1d42f712847 only (not d9649bb06011 / build a29b7b89691c),
  no ref2va cache leaves. A ref2va job there needs: staging (weights, adapter, tree, build, leaves) and a ref mode in the
  lane's job script (task 1599's files).
- yyz2-d30u08 lane /mnt/raid/smarton/fasth3-d30u08: complete for ref2va (t1707/job1707.sh, drive1707.py, t1700/tree-d9649bb06011,
  build-a29b7b89691c, transformer_ref, ref2v adapter). But device open fails: Device 5 eth core 27-25 timeout
  (task 1707 13:44 PST, task 1712 14:30 and 14:32 PST). Quad told by 1707 (note 04c4368b64789043). Not usable until fixed.
- yyz2-c21u08 lane /mnt/raid/smarton/fasth3-c21u08: has t1700/tree-d9649bb06011, build-a29b7b89691c, transformer_ref; lacks
  the ref2v adapter (minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors), the t1707 driver and job script. Held
  exclusively by Quad task 15765 since 14:29 PST.
- f201 lane: lacks tree, ref2v adapter, leaves (task 1707's notes, 14:43 PST); its gate said BUSY.

## Code read (subagent report, pipeline_minimax_h3.py = P; verify before building on it)
- Reference audio = 80 packed rows a second; 4.46-8.0 s all on one rung (86016 quad, 90368 4x8): no rung crossing.
- `_BucketState` holds one shape_key; `_denoise` rebuilds RoPE tables (P:4893), prepare_static_sources (P:4932), AdaLN
  indices + tilerow_remap + tsi + assembly_idx (P:4954-4978), `_index_shape_key` block (P:4985) when the key differs.
  A return to an earlier length rebuilds everything. Traces are kept (warm rung) unless the block-stack trace key changes
  (transformer_minimax_h3.py:712-719), e.g. tile-row map present or not.
- tilerow_remap (models/tt_dit/models/transformers/minimax_h3/adaln_tilerow.py) raises above 16 mixed tiles a device:
  then per-token gather, other trace key. Candidate cause of 421 -> 714 ms. To check on CPU by reference length.

## Driver plan
- drive1717.py = /home/smarton/fasth3/private/audio-ref/t1707/drive1707.py + arm a65 (6.5 s wav) + timers on
  _device_metadata, _row_indices, _assembly_indices, _output_indices, _adaln_segment, StateTensor.update,
  tx.prepare_static_sources, tx.release_traces, forward (seconds, traced, program cache entries before/after),
  tilerow_remap (with fallback spy); keep log lines with "adaLN tile-row".
- Plan, mode ref: a5-s42,a8-s42,a5-s42,a65-s42,a8-s42,a65-s42,anc-s42,anc-s42.

## Next step
1. CPU: tt-project/t1717/tilerow1717.py: mixed tiles a device by reference length (ref2va layout, both ladders).
2. Cut in `_denoise`: bounded per-rung cache of host tables by shape_key; tile-row path that does not fall back.
3. Device job on the first usable box with a ref2va lane (d30u08 once its chips read; else stage c21u08).

## 14:55 PST: hypotheses from the code read (not yet proven), and the 14:50 PST update

- 14:50 PST update (acked): yyz2-d30u08 off (no job, no lock call); ltx-rt tip is 2714361fe8e8 (rebase at
  landing, no device re-run for that); a one-job before/after pair on a usable box counts, load named;
  after a landing move the `serve:` line in /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt (a
  .bak-1212<letter> copy first); chain jobs carry CHAIN_BOX/CHAIN_TASK=1717.
- (a) First step at a new length is about 2x a steady step (5.9 against 2.6 s): looks like one untraced
  forward, a trace recapture. Places: `warm` false in `_denoise` (P:4855-4864), the block-stack trace key
  (transformer_minimax_h3.py:712-719: pad_to, tile map used, step selector, sol dense step, rows pins, sdpa
  fidelity), or `StateTensor.update(..., traced=traced)` on a rebuilt table (utils/tracing.py:28-87).
  Host table rebuilds are counted in the preamble, not in the first step.
- (b) The tile-row AdaLN fallback is unlikely to cause 421 -> 714 ms: mixed tiles come only from run
  boundaries (about ten in a ref2va layout), not from the audio length. Confirm on CPU.
- (c) 421 -> 714 ms (x1.70; serving's "full H3" request, shape unknown) is most likely a rung crossing
  (ref2va ladders P:416-433; reference audio adds 80 rows a second). The 10 s 1344x768 first+last+audio
  request stays on rung 90368 (4x8) from 4.46 to 8.0 s. To settle: ask sulphur which request it was; a CPU
  table of rungs by reference length and clip shape.
- Next: read P:4973-5011, the step loop to P:5210, tracing.py:28-87; CPU script tt-project/t1717/tilerow1717.py;
  rows file in /home/smarton/fasth3/data/t1717/ before 16:10 PST; obligation progress o671.

## 15:00 PST (after compaction 7)
- Update 14:58 PST: before arm = ltx-rt tip 2e1ce1686eb7 (task 1716 cut 2: pipeline_minimax_h3.py, references.py,
  test_policy_minimax_h3.py). Rebase onto it before the device pair. Land, serve line and sulphur note only after the
  device before/after holds. Warm-up job first (task 1709's job 583 gave no rows: cold kernel compiles).
- Code read done (no device data): StateTensor.update(traced=True) copies in place, so a table rebuild on a warm rung
  does not recapture. The first step's time includes device work queued after the preamble's last synchronize
  (AdaLN rows, tile map, tsi, assembly idx, logical_n, out idx, AdaLN segment, upload_levels(0)).
- New suspect, unread: SolRouteConstants.set(geo, sink_tokens) runs at every new sink (the sink grows with the
  audio reference length): transformer_minimax_h3.py:978-988, _set_sol_attention P:4229.
- No clip rows in tasks 1707 / 1709 data. Only line (blx04 job 583, cold, untraced, 5.0 s ref): packed 78095 ->
  rung 90368; preamble 16.7 s (rope 0.6 s); first step 29.6 s; steady 2730 ms/step.
- Boxes 15:08 PST: om-f3-gbh02 free but no ref2va lane (no transformer_ref, no ref2v adapter); f201 free, READY,
  transformer_ref there, task 1707 staging t1707/ (adapter upload pending), shared with task 1716; yyz2-c21u08
  held by Quad 15765; om-f3-gbh01 held by task 1714; yyz2-d30u08 off; blx04 closed for new jobs.
- Next: CPU table tt-project/t1717/tilerow1717.py (rung, mixed tiles, RoPE host s by reference length), rows file
  /home/smarton/fasth3/data/t1717/, obligation progress o671, box-log WAIT lines, sulphur question, hand-off.

## 15:12 PST (after compaction 8): hand-off state

Head 84b81f7c36e0 (notes and the CPU table script only; no code change). Rows file:
`/home/smarton/fasth3/data/t1717/ROWS-1717.md` (CPU table, the device lines of tasks 1663 and 1709, cause read,
what is MISSING).

Done this run:
- CPU table `tt-project/t1717/tilerow1717.py` / `.txt`: the 10 s 1344x768 first+last+audio cell packs 76399 rows
  with no audio ref and +80 rows a second of reference; with a 997-row prompt it crosses the 4x8 rung 76800 -> 90368
  at 5.03 s of reference. The adaLN tile map stays on at every length (no trace-key flip).
- Ruled out by code as a cost of a new length on a warm rung: condition-stream shapes (padded to arena caps),
  table refresh (in place), tile map flip, balanced pins (constant), Sol route constants (in place, preamble).
- Hypothesis (not measured): both leads are a rung crossing. A rung not yet visited = untraced first request plus
  program builds, then a trace capture on the next (+1.4 s on 12-09, task 1663); the steady step is the upper
  rung's (1.18x rows).
- Device evidence on record: task 1663 12-09 (ref2va, no audio, rung 90368): cold first step 9.7 s, first traced
  4.2 s, warm 2.8 s = steady 2.79 s. Task 1709 job 583 (cold, 5.0 s ref): 78095 -> 90368, 2730 ms/step.

Next run, in order:
1. Box: f201's ref2va lane if task 1707 has staged it (`/home/smarton/fasth3/data/t1707/f201/` markers ROWS-READY,
   CHAIN-END; its `job1707f.sh`, `chain1707f.sh`, the ref2v adapter and a tree are then on f201), in turns with
   tasks 1707 and 1716 and behind the serving worker's gate. Else set a ref2va lane up on om-f3-gbh02 (needs
   transformer_ref, the ref2v adapter 1.38 GB, a ref job mode; only through `tt-project/t1599/send1599.sh`).
2. Driver: copy `/home/smarton/fasth3/private/audio-ref/t1707/drive1707.py` to `tt-project/t1717/drive1717.py`, add
   an arm `a65` (6.5 s wav cut from `in/ref-a8.wav`), plan `wa5-s42,a5-s42,a8-s42,a5-s42,a65-s42`; once with task
   1707's prompt (all on rung 90368) and once with a prompt under 998 text rows (5.0 -> 8.0 s crosses 76800 ->
   90368). Warm-up job first (cold kernel compiles ate task 1709's 600 s). Count program-cache misses and trace
   captures in each first forward. Before arm: ltx-rt 2e1ce1686eb7 or the tip then.
3. `ttp note "FIRST: ..."`, then the cut: warm at load the rung(s) an audio reference can reach from the fl2v
   cell's rung (`_run_forced`), or pin the audio-ref request to one rung; for the steady jump an intermediate
   rung or the tuned tables on the upper rung. Stay out of `_register_residency` (task 1709).
4. Open question sent to sulphur 15:15 PST: shape of the 421/714 ms requests and their "packed sequence N ->
   bucket R" lines.

## 15:45 PST (run 6707, after compaction 2): measure-first job on blx04

- Update 15:25 PST: jobs go to blx04 through its broker (reason line in `tt-project/t1717/blx04-submit.sh`), 600 s, one FastH3 job at a time.
- Correction to the CPU table: it assumed 997 text rows. Task 1707's prompt (2432 bytes) packs 78095 rows with a 5.0 s ref
  (task 1709 job 583), so about 1296 more text rows: every reference length and the no-audio twin sit on rung 90368.
  No rung crossing with this request. An edge-crossing run needs a prompt of 758 < text rows <= 998.
- Job files in `tt-project/t1717/` (copies run from `/home/smarton/fasth3/data/t1717/job/`): `drive1717.py` (task 1707's
  driver + arm a65 + timers on the denoise preamble and each transformer forward), `run1717.sh <budget> <plan> <label:tree12>...`,
  `rows1717.py <out folder>` (writes rows.md), `job1.spec`, `chain1717.sh [spec] [step]` (done marker
  `/home/smarton/fasth3/data/t1717/chain-<step>.done`, rows copy `rows-<step>.md`), `blx04-submit.sh`, `unset.inc`.
- Before tree: `/home/smarton/fasth3/data/t1717/tree-2e1ce1686eb7` (git archive of ltx-rt 2e1ce1686eb7) over build a29b7b89691c.
- Job 1 (chain step j1, launched 15:43 PST, `ttp detach chain1717`): plan wa5,wa5,a5,a8,a8,a5,a65,anc at seed 42, one process.
  Out: `/home/smarton/fasth3/data/t1717/out/last/before/results.jsonl`, `rows.md`.
- Next: read rows -> `ttp note "FIRST: ..."` + `ttp note "ROWS ..."` + ROWS-1717.md (by 16:30 PST); then the cut.

## 15:46 PST (run 6707, after compaction 3)

- Head 7df444ae2d57 on ltx-rt 2e1ce1686eb7: notes and drivers only, no code change.
- blx04 broker job 593 = the measure-first / before arm (chain `chain1717b`, detached from run 6707; rc file
  `tt-project/state/runs/6707/chain1717b.rc`; chain log `/home/smarton/fasth3/data/t1717/chain.log`). Submitted
  15:41:42 PST, device open 15:45:18 PST, 600 s cap; exit 7 (out of time) sends it once more.
- Read when done: `/home/smarton/fasth3/data/t1717/chain-j1.done` (exit code), `rows-j1.md`,
  `out/last/before/results.jsonl` + `run.log`.
- Code read (not measured): on a warm rung a new reference length keeps the traces (`StateTensor.update(traced=True)`
  = `ttnn.copy` in place). Its cost is `rebuild` in `_denoise`: `_device_metadata` (host RoPE build, upload of
  rung-sized float32 cos/sin to 32 devices, device tilize), `_row_indices` x2, `tilerow_remap`, `_assembly_indices`,
  `_output_indices`; device work queued after the preamble's synchronize lands in the first step.
- Cut candidates: (B) bounded per-rung cache of a seen shape's tables (host side; device copies cost DRAM);
  (C) make the new-length path cheap where the table says it is slow; (A) pad reference rows to fixed lengths
  (changes the computation: RULE.txt first).
- Next: FIRST + ROWS notes and ROWS-1717.md by 16:30 PST; `ttp obligation progress o671`; then the cut, CPU tests
  beside `models/tt_dit/tests/unit/test_minimax_h3_shape_cache.py`, after tree, job 2 (`run1717.sh 570 <plan>
  before:2e1ce1686eb7 after:<sha12>` via `chain1717.sh <spec> j2`).

## 15:56 PST (run 6707, after compaction 4): job 593 read, FIRST and ROWS notes sent

- Job 593 (blx04, before arm, tree 2e1ce1686eb7) done 15:49 PST. Table and reading:
  `/home/smarton/fasth3/data/t1717/ROWS-1717.md` (top section), raw `rows-j1.md`, `out/last/before/`.
- Findings: (a) first step at a new reference length on a warm rung 3.01-3.03 s against 2.95-3.04 s seen and
  2.75 s later steps: no extra seconds, 0 misses; (b) no step jump, every length sits on rung 90368;
  (c) new wav costs 2.8 s a clip = 2.15 s audio encoder reload (task 1709) + 0.68 s encode;
  (d) the 5.9 s first step = first use of a rung in a worker (cold clip 8.04 s, 93 programs);
  (e) after the first shape change under a live decode trace every request rebuilds its tables (0.09 s host,
  about 0.16 s a request with the first-step delta), because on 4x8 (`traced` False) `StateTensor.update` rebinds
  and `_bound_before_traces` turns False (utils/tracing.py), so `_BucketState.holds` is False from then on.
- `ttp note FIRST`, `ttp note ROWS` and `ttp obligation progress o671` sent 15:56 PST.
- Next: (1) cut for (e): keep the rung tensors in place (copy into the trusted buffer when shape matches) also when
  not traced; CPU test in models/tt_dit/tests/unit/test_minimax_h3_shape_cache.py, run on base too (must fail);
  (2) look at what warm-up covers for the ref2va rung (P:3496-3600) and tell sulphur the call; (3) after tree
  `tree-<sha12>` + job 2 `run1717.sh 570 wa5-s42,a5-s42,a8-s42,a8-s42,a5-s42 before:2e1ce1686eb7 after:<sha12>`
  via a new spec and `chain1717.sh <spec> j2`; (4) checks, ponytail, land, notes, serve line.

## 16:12 PST (run 6707, after compaction 5): the cut is the rung, not the in-place update

- Cause of the step-time jump and of the overhead against fl2v: the 10 s 1344x768 first+last ref2va request packs to
  77690 rows + 80 a second of audio reference, just over rung 76800, and was padded to 90368 (16%).
- Cut: rung 80896 on `MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8`. Code commit a3e7bfe774d3 on the task branch,
  cherry-picked alone onto `ttp/t1717-audio-ref-cut-3-land` (worktree `/home/smarton/fasth3/data/t1717/land`) as
  **a4e6f5094eea** = the exact head for the pair and the landing. Tree `/home/smarton/fasth3/data/t1717/tree-a4e6f5094eea`.
- New CPU test `test_ref2va_4x8_rung_for_a_10s_clip_with_an_audio_reference`: head 7 passed (with the 13 s test);
  base 2e1ce1686eb7: 3 failed, 1 passed (`assert 90368 == 80896`).
- The code commit was made with `SKIP=check-models-do-not-import-tests` (the hook fails on
  `models/tt_dit/tools/diffvae_bench.py:756`, on ltx-rt since 978935ae2fce, not my file).
- `tt-project/t1717/RULE.txt` (written 15:59 PST, before the after arm) judges the pair.
- Job 2: `tt-project/t1717/job2.spec` (before 2e1ce1686eb7, after a4e6f5094eea, plan
  wa5-s42,a5-s42,a5-s43,a5-s44,a5-s42,a8-s42), chain step `j2`: done marker `/home/smarton/fasth3/data/t1717/chain-j2.done`,
  rows `rows-j2.md`, outputs `out/last/{before,after}/results.jsonl` and `clips/`.
- Next: read job 2 by RULE.txt (hashes per seed, else PSNR/SNR from the mp4s; repeat byte-equal; later steps
  at least 0.15 s faster); rows to ROWS-1717.md and `ttp note "ROWS ..."`; if it passes: `ttp checks --target
  origin/ltx-rt` in the land worktree, ponytail review on a4e6f5094eea, `ttp push`, landed note, sulphur note,
  serve line. Not done, follow-ups: in-place table update on 4x8 (0.09 s), the same rung on the quad ladder,
  rungs for the other served ref2va cells, the fl2v twin on blx04.

## 16:13 PST (run 6707, after compaction 6): update of 16:05 PST acted on; the pair moves to f201

Coordinator update 16:05 PST (binding): (1) warm-up of the padded length at load, note to sulphur; (2) the 0.09 s
table rebuild: fix if small, else give its seconds; (3) size the twin first, build the rung only if the twin runs
shorter; (4) blx04 is held by sulphur since 15:54 PST (hold file, read only): the before/after job goes to f201;
(5) pair on the exact head before `ttp push`.

Done:
- blx04 chain `chain1717j2` was refused at submit by sulphur's hold (no job ran); stopped with `ttp detach --stop`.
  `tt-project/t1717/job2.spec` is the blx04 spec, usable only once the hold lifts.
- Twin sized by code: the 10 s 1344x768 first+last request on the t2va transformer packs just over 76800 and takes
  rung 82688 of `MINIMAX_H3_BUCKET_LADDER_4X8` (base pipeline `_table_floor_rungs()` returns `()`; only Flash adds
  77824). The audio-ref request takes 90368 on the ref2va ladder. So the twin runs shorter: the build condition
  holds, the rung 80896 stays (land head a4e6f5094eea). To confirm from task 1707's `fl` rows (column seq_padded in
  /home/smarton/fasth3/data/t1707/ROWS-BEFORE.tsv); none at 16:25 PST.
- Warm-up: `warmup(references=...)` in the pipeline walks every rung of the pipeline's ladder, so the tree's own
  warm-up covers the reference path and the new rung. No tree change. Note sent to sulphur with
  `ttp note --reply 43880bc943f890c3` (queued): warm one 10 s 1344x768 first+last ref2va request per served cell.
- Update point 2 (0.09 s table rebuild after the first shape change, `StateTensor._bound_before_traces` in
  models/tt_dit/utils/tracing.py): not fixed here, it touches trace safety; follow-up with its 0.09 s a request.

f201 lane (from task 1707's scripts, read only): T=/home/smarton/fasth3-f201, build $T/build-a29b7b89691c,
$T/venv/bin/python, models $T/models/minimax-h3 and $T/models/lightx2v-h3-turbo, caches $T/cache/jit|dit,
lock file $T/job.lock, base tree $T/tree-2b2e9aef9905. 1707's chain submits
`ssh f201 "tt-device-mcp run-bg -w $T -t 600 --preemptable '<job> ...'"` through chain_job with
CHAIN_BOX=f201 CHAIN_TASK=1707 under `ttp lock --timeout 1500 f201`.

Next step: write `tt-project/t1717/job1717f.sh` (both arms in one job, before 2e1ce1686eb7 then after
a4e6f5094eea, driver drive1717.py, own folder $T/t1717), stage with rsync --copy-dest, `ttp occupancy f201 --step
test`, launch the chain detached, hand off `waiting` on its rc. RULE.txt names blx04; the box is now f201, the
criteria stay.

## 16:35 PST 12-12: order o675 (message id 5048) acted on, routes down, hand-off waiting (run 6707)

- The 16:20 PST update (padding lead) is acked. Part A went out 16:24 PST as `ttp note 'FIRST ...'`, from code and logs:
  - 10 s 1344x768, t1663 prompt: first+last 77690 rows, text 73475 (serving's Flash log: 77910 with its prompt).
  - MINIMAX_H3_DYNAMIC_LENGTH=0 (ladder): LightX2V 4 and ErosMax v1t first+last 82688, text 76800; Flash first+last 82688
    (77824 barred on this canvas, pipeline_minimax_h3_flash.py:33-36), text 73728. Tree default (dynamic): 77824 / 73728.
  - 90368 is the ref2va ladder only: plain first+last pads 6.4%, not the lead's 16%.
  - 79872 (serving, Flash) is no rung on ltx-rt 2e1ce1686eb7 nor in its history: needs serving's log line and load line.
  - estimate: 82688 -> 78848 saves about 0.5 s a clip at 4 forwards, 0.7 s at Flash 6 (0.03 s per 1000 rows a forward).
  - ladder: pipeline_minimax_h3.py:426-428; pick :461 and :2255-2273; no env sets a rung; arm = bucket_ladder= kwarg
    (:952, :1326) with 78848 (1024 step) or 79872 (2048 step) added.
  - records: task 1243 (the switch is not behind the sign-text wobble), task 1200 (dynamic off changes pixels against
    main), task 1660 (Flash dynamic=1 + BF16 encoder: 0.95 s faster, missed its rule at seed 42: flicker 120.5%,
    background 1.202 against 1.10). The 12-01 warm LightX2V first+last flicker record: not found.
- Route tests 16:24 PST: f201 and om-f3-gbh02 "route (bridge or tunnel) down: the loopback forward refused the
  connection"; the blx04 hold file is still there. WAIT lines written. No device job ran in run 6707.
- New files in tt-project/t1717/: job1717.sh (one arm on f201, T1717_TREE=<12 hex>), job1717f.sh (the audio-ref pair:
  before 2e1ce1686eb7 then after a4e6f5094eea in one job), RULE-padding.txt (pass rule of the padding arms, written
  before any clip), probe1717.sh (the wait; copy in /home/smarton/fasth3/data/t1717/job/).
- NOT done, part B's job body. Plan: drive1717.py mode fl, one load with bucket_ladder = base + (78848, 79872); force
  the rung per clip (the warm-up's forced-bucket path, :2262-2270: read it before use): arm 1 82688, arm 2 78848,
  arm 3 79872, one text clip unforced (76800); a w clip per new rung first; seed 42, then 43 and 44 if room. Check arm 1
  against an as-served clip of the same seed (final latent bit-equal), so the wider ladder itself changes nothing.
  Stage only changed files with --link-dest against task 1707's tree on the box; submit with chain_job (CHAIN_BOX,
  CHAIN_TASK=1717) under `ttp lock <box>` after `ttp occupancy <box> --step test` and the warm-cover check.
- Then: the ROWS note, pairs under /home/smarton/fasth3/data/t1717/padding/, the table by 18:15 PST (Flash from task
  1713, ErosMax from task 1712), a landing per model that holds, the warm-up at load, the audio-ref pair on the exact
  head (job1717f.sh on f201, or chain1717.sh with job2.spec on blx04 once the hold lifts), checks, ponytail, ttp push.

## 17:02 PST 12-12: run 6724, order o675 (the 16:45 PST update): steps 1 and 2 sent, part B's job ready, no box

Done in this run (no device job ran: every guest route refused at 16:50-16:53 and f201 again at 17:01 PST; blx04 is
under the serving project's test hold, its task 10416, gate not passed at 17:02 PST, latest 23:54 PST; exabox
connection down):
- Step 1: the `FIRST2:` note (about 16:48 PST) and the reply to the serving project, note 67601c15ed247369 (answer to
  2887cd6f2f9b04c5), with correction note 8705abed5b67270f (the 79872 bucket holds a reference of up to 24.5 s at the
  served prompt length; pre-warm 79872 on the ref2va twin for audio ref). Table and texts:
  `/home/smarton/fasth3/data/t1717/FIRST2.md`, `first2-note.txt`, `first2-sulphur.txt`.
- Step 2 (sizing, estimates at 0.03 s per 1000 rows a forward): the 2048 edge costs a served-length prompt 1898-1962
  rows = 0.23/0.35/0.47 s a clip at 4/6/8 forwards; a 1024 step saves at most 0.12/0.18/0.25 s; a 256 step at most
  0.22/0.32/0.43 s but multiplies the lengths to warm (each cold once, 4-8 s). Recommendation: no 256 rule; 1024
  between 73728 and 81920 only if part B shows 0.1 s a clip or more at 78848 against 79872 with the picture held; it
  is a serving-side setting (H3_BUCKET_STEP), no tree change.
- Step 3 (part B, the LightX2V padding arms): files in `tt-project/t1717/` and copies in
  `/home/smarton/fasth3/data/t1717/job/` (the chain reads them there):
  - `drive1717b.py`: task 1707's driver with arms fl (our prompt, 77824), flp (served-length prompt, 489 tokens, 79872),
    flq (the same with a rung every 1024 rows from 73728 to 81920: 78848), tx and txp (text clips: 73728, 75776); it
    sets `pipeline.bucket_ladder` and the prompt per clip; test `test_t1717b`; rows keep the T1707 names.
  - `in/prompt-long.txt`; `job1717b.sh` (the job body on the box, tree read in place from task 1707's
    `$T/t1707/tree-d9649bb06011`, mode fl, last word `serve`); `job1717bf.sh` (the broker wrapper, RESULT1717 line).
  - `chain1717b.sh`: f201 through its broker, `-t 600 --preemptable`, budget 570 s, label `pad`, plan
    `wfl-s42,wflp-s42,wflq-s42,wtx-s42,fl-s42,flp-s42,flq-s42,tx-s42,fl-s43,flp-s43,flq-s43,fl-s44,flp-s44,flq-s44`;
    gate1597 check, occupancy check, `ttp lock f201` a job, warm cover and the box-hours line through chain_job
    (CHAIN_BOX=f201, CHAIN_TASK=1717); a stopped job is sent again (up to 4 tags `t1717padj<i>`) until the rows hold a
    timed seed-42 clip of every arm; a lost ssh ends it with `ROUTE` (no ssh loop). State, logs, rows and the flp/flq
    clips: `/home/smarton/fasth3/data/t1717/padb/` (`CHAIN-END`, `out/pad/results.jsonl`, `out/pad/clips/`).
  - `probe1717b.sh`: the wait probe (chain ended, or no chain runs and f201 answers with its gate at GO).
  Checked without a device: python syntax, `bash -n`, `ttp killscan`, the plan parser self-test (14 clips, 4 warm, the
  refusals). Not checked: a run on the box (the tree path, the ladder switch between clips, the long prompt's row count).
- WAIT lines of this run are in the box log (f201 from 16:29 PST, blx04 from 16:44 PST).

Exact next step: when `tt-project/t1717/probe1717b.sh` passes on the route, start
`ttp detach pad1717 --idle-ok "waits on the f201 broker" -- bash /home/smarton/fasth3/data/t1717/job/chain1717b.sh`
and wait on its CHAIN-END. Then: rows from `padb/out/pad/results.jsonl` (seconds a clip, stage split, 'packed sequence
N -> bucket R' per arm), the picture lines of flq against flp from the same noise with h3_clip_measures.py and
h3_bg_stability.py through `fasth3-cpu`, judged by RULE-padding.txt; the `ROWS` note; the recommendation on the 1024
step to the serving project. The rung cut 80896 (land head a4e6f5094eea) stays unpushed: as served no audio-ref
request lands on it (they pad to 79872); only the 4-picture request would move from 81920 to 80896, and its
before/after pair has not run.

### 17:10 PST 12-12 (run 6724, after the ROWS note)
- ROWS note sent 17:03 PST (text: /home/smarton/fasth3/data/t1717/rows-note-1710.txt; also in ROWS-1717.md). FIRST2 sent before it.
- New, before any clip: `tt-project/t1717/RULE-padding-arms.txt` (arm 1 = flp as served 79872, arm 2 = flq 78848; fl and tx are
  reference rows). RULE-padding.txt line 2 governs: flq must be at least 0.3 s under flp, else "no gain" and the 1024 step is
  not recommended to serving. The 0.1 s of my 16:48 PST notes gives way to it. Estimate bound for the 1024 step: 0.12/0.18/0.25 s
  at 4/6/8 forwards, so "no gain" is the expected outcome.
- `rows1717b.py <results.jsonl>`: one line a clip, MEAN per arm, PAIR flq - flp per seed, FL-TX per seed.
- `measure1717b.sh`: picture lines for flp/flq pairs through fasth3-cpu (first_frames, still_flicker, bg stability, last-frame
  PSNR with last1717b.py) into /home/smarton/fasth3/data/t1717/padb/measures.jsonl. still_flicker alone runs over 2 min a clip:
  start it with `ttp detach`, never inline.
- Smoke test of the tools on two old clips: tmp/smoke1717b.sh, log /home/smarton/fasth3/data/t1717/padb/smoke.log (ends SMOKE-END).
- No device job ran in run 6724: f201 route refused 16:50 and 17:01 PST, blx04 under the serving project's test hold, exabox down.
- Exact next step: `/home/smarton/fasth3/data/t1717/job/probe1717b.sh` exits 0 -> if no CHAIN-END:
  `ttp detach pad1717 --idle-ok "waits on the f201 broker" -- bash /home/smarton/fasth3/data/t1717/job/chain1717b.sh`, hand off
  waiting on the same probe; when CHAIN-END says DONE: `python3 tt-project/t1717/rows1717b.py
  /home/smarton/fasth3/data/t1717/padb/out/pad/results.jsonl`, then `ttp detach meas1717 --step none -- bash tt-project/t1717/measure1717b.sh`,
  judge by RULE-padding.txt + RULE-padding-arms.txt, update the ROWS note, tell sulphur.
- Smoke test result (17:12 PST, two old clips of job 593, through fasth3-cpu): still_flicker ran 216 s a clip (243 frames),
  h3_bg_stability.py --pair 39 s; both gave valid JSON. So measure1717b.sh needs about 8 min a seed (two clips): detached.
- 17:11 PST: correction sent (coordinator note; sulphur note 461b7de6726c3e9f): the 1024 step's bar is 0.3 s, not 0.1 s.
- 17:13 PST: result.json of run 6724 written (waiting on probe1717b.sh, standard wake).

## Run 6735, 17:35-17:56 PST 12-12 (state after the 3rd compaction)

Order of the 17:32 PST update: (1) padded-length job on blx04, (2) report by 18:20 PST, (3) cut 3.

### Padded-length job (order o675 part B)
- Chain `pad1717` (ttp detach, run folder 6735), step `pb1.1`, spec `tt-project/t1717/jobb.spec`, driver
  `tt-project/t1717/chain1717p.sh`. Started 17:40 PST. Still refused at 17:55 PST (try 14): blx04 takes one FastH3
  job at a time and tasks 1709, 1716, 1712, 1713, 1707 share the line; another owner's job waited too.
- Done marker: `/home/smarton/fasth3/data/t1717/chain-pb1.done`; rows land in
  `/home/smarton/fasth3/data/t1717/out/lastpad/rows.md` and `rows-pb1.md`.
- After the job: `measure1717b.sh` (clips of `out/lastpad/pad/clips`) through `ttp detach meas1717 --step none`,
  the verdict by `RULE-padding.txt` and `RULE-padding-arms.txt`, a `ttp note "ROWS ..."`, the note to sulphur.
- Estimate if it has not run by 18:20 PST: 0.03 s per 1000 padded rows a forward, so the 1024 step saves at most
  0.12 / 0.18 / 0.25 s a clip at 4 / 6 / 8 forwards: under the 0.3 s bar, "no gain" expected.

### Cut 3: the cause and the change
- Cause, read in code: a request at a rung that is not warm in the pipeline state runs untraced and compiles, and
  `_denoise` then calls `_release_denoise_traces()`, which drops the denoise traces of EVERY rung, so each other
  rung pays a capture on its next request. On the tree ladder every rung is warmed at load. A served worker sets
  its own ladder (a rung every 2048 rows) after the load and drops `_buckets` on a model switch, so its rungs
  (79872 for first+last plus audio reference, 81920 for four pictures) are cold at first use.
- Job 593 showed a new reference length on a warm rung costs no extra first step (3.01/3.03 s); the +2.8 s there
  is the audio encoder reload (task 1709's cut 1).
- Change: branch `ttp/t1717-cut3-warm-rungs` in `/home/smarton/fasth3/data/t1717/land`, head 230923b6c76e on
  origin/ltx-rt 2e1ce1686eb7, +15 -4 in pipeline_minimax_h3.py, +32 in test_flash_minimax_h3.py.
  `warmup(rungs=(...), rung_requests={rung: request})` binds the named rungs, captures their traces, runs nothing
  else. The host names every rung it serves in one call (a cold rung's bind drops the others' traces; the capture
  pass then restores the named ones).
- CPU test, passed with the existing warm-up test:
  `models/tt_dit/tests/models/minimax_h3/test_flash_minimax_h3.py::test_warmup_of_named_rungs_binds_them_all_then_captures_them_and_runs_nothing_else`
  (env: build `/home/smarton/fasth3/data/builds/a29b7b89691c`, see run 6724's section).
- Commit made with `SKIP=check-models-do-not-import-tests` (fails on diffvae_bench.py:756, not ours).
- The older land branch `ttp/t1717-audio-ref-cut-3-land` (a4e6f5094eea, the 80896 rung) stays unpushed.

### Next steps, in order
1. 18:20 PST: `ttp notify` with what exists on the padded-length job (rows if run, else why not and the estimate).
2. Device pair for cut 3: copy the tree to `/home/smarton/fasth3/data/t1717/tree-230923b6c76e`; a ref-mode driver
   variant with the served ladder (`_serve_ladder` of drive1717b.py) and, in the after arm, a timed
   `pipeline.warmup(rungs=(79872,), rung_requests={79872: <a5 request>})` after the ladder is set; plan with no
   warm clip first (a5-s42, a8-s42, a5-s42, a65-s42); spec `before:2e1ce1686eb7 after:230923b6c76e`; its chain
   step behind the padded-length job.
3. Then `ttp checks --target origin/ltx-rt`, the ponytail lane on the exact head, `ttp push`, the landed note, the
   note to sulphur (the call to make after it sets its ladder and after each switch), `bin/fasth3-gap-row`.

## Run 6735, 17:56-18:05 PST 12-12 (state save after the 4th compaction)

- Land branch `ttp/t1717-cut3-warm-rungs` (worktree `/home/smarton/fasth3/data/t1717/land`) is now at
  **fe54d7530111** (amended from 230923b6c76e): `warmup(rungs=..., rung_requests=...)`, +16 -4 in the pipeline,
  +32 in the test file. CPU test by id passes
  (`test_flash_minimax_h3.py::test_warmup_of_named_rungs_binds_them_all_then_captures_them_and_runs_nothing_else`).
- Cause corrected: our jobs and the served single-box pipelines run `trace_denoise: false, bucket_denoise: true`.
  The first request at a rung not yet visited compiles that rung's denoise programs in its first step (5.9 s
  against 2.0-2.6 s). The "drops every rung's trace" part holds only on a traced denoise (the quad). Serving's
  `h3_shape_warm` (worker.py:1889) warms ref2va with picture-only references at natural rungs: nothing warms
  10 s 1344x768 first+last plus audio reference (78095-78335 rows -> rung 79872), so it is cold at the first user
  request.
- Driver `tt-project/t1717/drive1717.py`: new switches `T1707_SERVE=1` (serving's dense ladder on top of the
  tree's) and `T1717_WARM="<rung>:<arm>,..."` (after the ladder is set, call `pipeline.warmup(rungs=...)` when the
  tree has the argument; a `warm_rungs` row either way).
- Padded-length chain `pad1717` (step pb1.1) waits for blx04's turn since 17:40 PST (try 19 at 18:00 PST; another
  owner's job and task 1716's job ahead). Coordinator facts 18:00 PST: ErosMax (task 1712, job 609): 75776 9.45 s,
  76800 9.41 s, 77824 9.53 s, pictures held, "no gain": goes in my table. Jobs cut by a user job end exit 7: after a
  cut, re-send only the missing clips.
- Next: (1) by 18:20 PST `ttp notify` + `ttp note "ROWS ..."` with what there is; (2) stage the cut-3 pair:
  `tree-fe54d7530111` with COMMIT, a run script that exports `T1707_SERVE=1 T1717_WARM=77824:anc,79872:a5`,
  `job3.spec` (plan `anc-s42,a5-s42,a8-s42,a5-s42,a65-s42`, `before:2e1ce1686eb7 after:fe54d7530111`), lint, chain
  step behind pb1; (3) rows, checks, ponytail lane, push, landed note, note to sulphur.

## Run 6735, 18:17-18:35 PST 12-12 (state save after the 6th compaction)

- Padded-length job (order o675 part B, LightX2V): broker job 617 on blx04, 18:05-18:16 PST, exit 0, all 14 clips.
  Rows `/home/smarton/fasth3/data/t1717/rows-pb1.md` (out dir `out/lastpad`). 77923 rows -> 79872 (as served):
  12.44 / 12.19 / 12.15 s (seeds 42/43/44); -> 78848: 12.22 / 12.30 / 12.26 s; pair -0.22 / +0.10 / +0.12 s, mean
  0.00 s. 77690 -> 77824: 12.43 s. Text 73642 -> 73728: 10.64 s. Verdict by RULE-padding.txt: no gain. ROWS note
  sent 18:20 PST (no `ttp notify`: the coordinator reports to the chat from the note). Picture lines: detached
  job `meas1717` (`$TTP_RUN_DIR/meas1717.rc`), output `/home/smarton/fasth3/data/t1717/padb/measures.jsonl`.
- Review of head fe54d7530111 (subagent, tt-ponytail-review rules): one block finding. On the `rungs` path
  `warmup` still set `trace_audio` False; an untraced audio decode beside a live audio trace raises
  "release audio traces before eager warmup" (vocoder_ltx.py:501), so the call would fail on a live host.
  Fix: `self.trace_audio = trace_audio and rungs is not None` (audio decodes as served there), an assertion for
  it in the test, three unneeded set-up lines deleted from the test.
- New land head **347da6f53d63** (347da6f53d639faab210423fe9b2eb9fba5a7779) on origin/ltx-rt 2e1ce1686eb7,
  +49 -6. CPU test passes (2 passed with `-k "warmup or warm"`). After-arm tree
  `/home/smarton/fasth3/data/t1717/tree-347da6f53d63`, same build a29b7b89691c.
- Chain c3 stopped before any submit (18:21 PST) and started again on the new head as detached job
  `chain1717c2` (`$TTP_RUN_DIR/chain1717c2.rc`); done marker `/home/smarton/fasth3/data/t1717/chain-c3.done`,
  rows `/home/smarton/fasth3/data/t1717/rows-c3.md`, arms list `chain-c3.arms`.
- `ttp checks --target origin/ltx-rt --worktree /home/smarton/fasth3/data/t1717/land --detach` started again on
  the new head (the run on fe54d7530111 had passed, 4 checks). Second review of the new head: subagent, writes
  `$TTP_RUN_DIR/ponytail.json`.
- Next: when chain c3 is done read rows-c3.md and both arms' results.jsonl; ROWS note; rows into
  `/home/smarton/fasth3/data/t1717/ROWS-1717.md`; then `ttp checks --result`, ponytail verdict pass on
  347da6f53d63, `ttp push` from the land worktree, `ttp note "landed: ..."`, the note to sulphur, the serve line,
  `bin/fasth3-gap-row`.

## Run 6735, 18:30 PST 12-12 (state save after the 7th compaction)

Done since the last save:
- Second review (tt-ponytail-review) on land head 347da6f53d63: pass ($TTP_RUN_DIR/ponytail.json of run 6735, a later
  run needs the lane again only if the head changes). One open note: a named rung with no entry in `rung_requests`
  runs the default request halved until it fits; a clear ValueError would be better (not applied).
- `ttp checks --target origin/ltx-rt` on 347da6f53d63: 4 checks passed (run 6735's checks.log).
- Picture lines of 78848 against 79872 in /home/smarton/fasth3/data/t1717/rows-pb1.md; ROWS notes sent (18:19 and
  about 18:25 PST). Verdict stands: no gain (LightX2V mean 0.00 s; seed 42 fails flicker and background). ErosMax
  (task 1712, job 609): no gain. Both are in /home/smarton/fasth3/data/t1717/ROWS-1717.md.
- Traced or not (coordinator's point of 18:24 PST): answered in a note at 18:27 PST and in ROWS-1717.md. LTX_TRACED
  is not read by an H3 worker; the tree's preset decides: (4, 8) one galaxy untraced, (4, 32) quad traced. Single box:
  dense ladder holds, audio-ref request runs at 79872. Quad: tree ladder, 90368.
- box-hours line for job 617 added (660 s).

Open:
- Chain `chain1717c2` (step c3, before 2e1ce1686eb7, after 347da6f53d63) waits for its turn on blx04 (18:28 PST:
  task 1713's job goes first). Done marker /home/smarton/fasth3/data/t1717/chain-c3.done, rows in
  /home/smarton/fasth3/data/t1717/rows-c3.md, arms' results under /home/smarton/fasth3/data/t1717/out/j*/.
  The chain was started by run 6735 with `ttp detach`; if it is gone and chain-c3.done does not exist, start it again:
  `ttp detach --idle-ok "waits on the blx04 broker" --step none chain1717c3 -- bash /home/smarton/fasth3/data/t1717/job/chain1717c.sh`
  (it sends only arms without a line in chain-c3.arms).

Exact next step (a standard-tier wake once chain-c3.done exists):
1. Read rows-c3.md and both arms' results.jsonl: first-step seconds per request (anc, a5, a8, a5, a65), steady step,
   clip seconds, overhead against anc, the after arm's `warm_rungs` row (seconds of the warm-up call). a65 may be
   missing in both arms (255 s window per arm): say so.
2. `ttp note "ROWS ..."`, add the rows to ROWS-1717.md, box-hours line for the job.
3. If the after arm's first step at 79872 is within 1.0 s of warm: land. In /home/smarton/fasth3/data/t1717/land:
   check origin/ltx-rt has not moved (else rebase, rerun the two warmup tests, checks and the review lane on the new
   head, and the pair is then on an older head: say so or rerun), `git diff --numstat origin/ltx-rt...HEAD` (49
   added), `ttp push`, `ttp note "landed: <sha> ..."`, `ttp note --to sulphur "... [Authored by AI]"` (call
   pipeline.warmup(rungs=(...), rung_requests={rung: request}) after h3_dense_ladder at build and after each swap;
   79872 with a first+last plus audio-reference request on ref2va; seconds before and after; the 1024 step gives no
   gain), the serve line in /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt (copy to .bak-1212<letter> first),
   bin/fasth3-gap-row if a row of bin/fasth3-rows-owners.json is ours.
4. If not within 1.0 s: say what the rows show, no landing.

## Run 6755, 18:49-19:05 PST 12-12 (state save after the 3rd compaction)

Done this run so far:
- Job 624 (blx04, 362 s on the device, ended 18:49 PST, exit 0) is the first cut-3 pair. Its after arm ran tree
  fe54d7530111, NOT the land head 347da6f53d63: `chain1717c.sh` reused a spec file an earlier launch left. Fixed (the
  spec is written anew each launch). Rows in `/home/smarton/fasth3/data/t1717/rows-c3.md`, out folder
  `/home/smarton/fasth3/data/t1717/out/j1212-184234/{before,after}`; ROWS note sent.
  LightX2V ref2v 4 forwards on base H3, 10 s 1344x768, seed 42, serving's ladder (rung every 2048), host load 26-37:
  - before 2e1ce1686eb7: anc (process-cold) 37.49 s; a5 first at rung 79872 19.02 s, steps 4.849/2.562/2.564/2.573,
    misses vae_encode 101 + denoising 17; a8 15.21 s; a5 again 12.50 s; a65 15.29 s.
  - after (fe54d7530111): warm_rungs call 38.7 s; anc 15.31 s (2.94 s of it the audio trace capture); a5 12.50 s, steps
    2.813/2.58/2.584/2.58, 0 misses; a8 15.45 s; a5 again 12.58 s; a65 15.29 s. Clip hashes equal between the arms.
  - a8 and a65 cost 2.7-2.9 s more: the audio encoder reload on a new soundtrack (cut 1, task 1709), not cut 3.
- origin/ltx-rt is 7521c0d87053 (one C++ dispatch-kernel commit past 2e1ce1686eb7, Python the same); `ttp push` rebases.
  Build key a29b7b89691c holds for 2e1ce1686eb7 and 347da6f53d63. No rebase of the land head by hand.
- Chain c4 on blx04 (the pair on the exact head) is refused: sulphur's test hold
  `/home/smarton/sulphur/ltx-server/tt-project/state/holds/blx04.test-hold` (since 18:36 PST, at the latest until
  02:36 PST 12-13). Never moved or worked around. Its detached runner: rc file
  `/home/smarton/fasth3/tt-metal/tt-project/state/runs/6755/chain1717c4.rc`, state
  `/home/smarton/fasth3/data/t1717/chain-c4.state` (c4.1 pending/refused, no job id).
- Update of 18:57 PST (acked): the second pair goes to f201 (guest rules: preemptable, body at most 570 s, warm-cover
  before each submit, `ttp lock f201` per job, rows name the box, its 160 W limit and the 1-minute load, box-hours
  line per job, first clip against its blx04 twin by bytes). Order o674 (user msg 5070): spread device work over idle
  boxes; this is what changed for it.

f201 state read at 19:01 PST: `/home/smarton/fasth3-f201/t1717` does not exist; task 1707's folder
`/home/smarton/fasth3-f201/t1707` has `tree-d9649bb06011` (the link-dest), `in/ref-a5.wav`, `in/ref-a8.wav`,
`in/t1663/{first.jpg,last.jpg,prompt.txt}` with the same sha256 as ours (read in place by env). `ref-a65.wav` is only
local (`/home/smarton/fasth3/private/audio-ref/t1717/in/ref-a65.wav`, 832044 bytes). Gate at 19:00 PST: BUSY, job 887
of another FastH3 task runs; warm-cover 0, occupancy 0.

Exact next step (f201 route, nothing of it written yet at 19:05 PST):
1. `tt-project/t1717/job1717.sh`: admit arm `a65` in the plan check, pass `T1707_SERVE` and `T1717_WARM` into the
   `env -i` run list.
2. `tt-project/t1717/job1717f.sh`: before 2e1ce1686eb7 (at most ~270 s), after 347da6f53d63 with what is left, labels
   fresh per job, word `build`, `T1707_SERVE=1 T1717_WARM=77824:anc,79872:a5`, inputs from `$T/t1707/in` by env.
3. Stage script (dry run first; trees with `-c --link-dest=$T/t1707/tree-d9649bb06011`, nothing over 200 MB),
   `chain1717f.sh` after `/home/smarton/fasth3/data/t1717/job/chain1717b.sh`, a probe, `ttp killscan` on each.
4. Ledger entry for the folder on f201, then `ttp detach ... --idle-ok "waits on the f201 broker" --step none`.
5. Stop chain c4 once the f201 chain is up (no duplicate pair).
6. ROWS-1717.md (job 624 rows with the caveat), rows-pb1.md (the two ErosMax lines), result.json waiting on the chain.
After the pair passes on 347da6f53d63: `ttp push` from `/home/smarton/fasth3/data/t1717/land`, landed note, note to
sulphur, the serve line, `ttp obligation receipt o671`.

## Run 6755, 19:05-19:12 PST 12-12 (state save after the 4th compaction)

Done since 19:05 PST:
- f201 route staged for the pair on the land head 347da6f53d63: `stage1717f.sh` ran, `/home/smarton/fasth3/data/t1717/c3f/STAGED`
  exists; on f201 `/home/smarton/fasth3-f201/t1717/tree-2e1ce1686eb7` and `tree-347da6f53d63` (pipeline sha256 prefixes
  230bd6c265f196b8 and 9f36189b93255677), `job1717.sh`, `job1717f.sh`, `in/ref-a65.wav`. Change ledger entry 9754 on f201
  (undo: `ssh f201 rm -rf /home/smarton/fasth3-f201/t1717`).
- `chain1717f.sh` (f201 chain, not launched) and `probe1717f.sh` written in `/home/smarton/fasth3/data/t1717/job/`, copies here.
- `job1717.sh` admits arm a65 and passes T1707_SERVE and T1717_WARM; `job1717f.sh` runs before 2e1ce1686eb7 and after 347da6f53d63
  with serving's ladder and the warm rungs.
- Chain c4 (blx04, arms before:2e1ce1686eb7 after:347da6f53d63) runs detached from run 6755: log
  `tt-project/state/runs/6755/chain1717c4.log`, state `/home/smarton/fasth3/data/t1717/chain-c4.state`. Refused each minute
  (another owner's job waits in blx04's queue), no job id at 19:11 PST.

Update of 19:08 PST (binding): the pair goes to whichever of blx04 and f201 opens first, never to both; the job itself checks that
the after arm's tree is the land head and prints its HEAD into the rows; no `ttp push` before that pair passes; hand back waiting
at light tier while only the chain is pending. On f201: `fasth3-warm-cover f201` before each submit, stay off while
`/etc/ltx-host/deploying` is present or sulphur's update or export test (about 20:00 PST) holds the box.

Exact next step: (1) add the land-head check to `job1717f.sh` and `run1717c.sh`; (2) make the two routes exclude each other
(a route submits only while the other chain's state holds no job id); (3) launch the f201 chain detached; (4) hand off waiting.
After the pair passes: push 347da6f53d63 from `/home/smarton/fasth3/data/t1717/land`, the landed note, the note to sulphur, the
serve line, `ttp obligation receipt o671`.

## Run 6755, 19:12-19:20 PST 12-12: the pair on the land head is out, one box only

- One-box rule: both chains submit through `job/pair-submit.sh <route> <submit...>` (folder lock `pair-c4.lock`, marker
  `/home/smarton/fasth3/data/t1717/pair-c4.sent` = "<route> job <id> sent <time>"). Chain c4 (blx04) calls
  `job/blx04-submit.sh`, now a 1-line wrapper (copy here: `blx04-submit-pair.sh`) around `job/blx04-submit-real.sh`.
  The f201 chain removes its marker when its job ended without both arms' rows.
- Land-head check in the job: `job1717f.sh` (f201) and `run1717c.sh` (blx04) refuse unless tree-347da6f53d63 has that
  COMMIT and the two changed files match `land-347da6f53d63.sha256` (made from `git show HEAD:<file>` of the land
  worktree); both print a LANDHEAD line; every row carries `tree`. Staged on f201 (job1717f.sh sha256 c7cb765253977cdf).
- f201 chain launched 19:16 PST: `ttp detach chain1717f`, rc file `tt-project/state/runs/6755/chain1717f.rc`, log beside
  it, per-job logs `/home/smarton/fasth3/data/t1717/c3f/<tag>.log`, end line `c3f/CHAIN-END`. It checks occupancy, the
  marker, `/etc/ltx-host/deploying`, gate1597 and (in chain_job) warm cover before each submit.
- Wake: `bash /home/smarton/fasth3/data/t1717/job/probe1717p.sh` (0 when the pair's chain ended, or 21:45 PST), then
  `bash job/onpass1717.sh` judges each pair folder with `job/judge1717.py` into `c4-verdict.txt`.
- Rows files: ROWS-1717.md has job 624's table with the caveat; rows-pb1.md has the two ErosMax lines.

Exact next step at the wake: read `c4-verdict.txt`. PASS on 347da6f53d63: stop the other chain
(`ttp detach --stop chain1717c4|chain1717f --why "the pair ran on the other box"`), `ttp note "ROWS ..."`, add the rows to
ROWS-1717.md, then in `/home/smarton/fasth3/data/t1717/land`: `git diff --numstat origin/ltx-rt...HEAD`, `ttp push`
(detached), `ttp note "landed: ..."`, the note to sulphur, the serve line, `ttp obligation receipt o671`. On f201 the first
clip (anc) is checked against its blx04 twin by bytes: frames 0a5d9e4e2b1c64c70985, audio 0172383c443ea48b0b7a.
No pair by 21:45 PST: say so, keep the chains, hand off waiting again.
- 19:22 PST: the daemon refused `onpass1717.sh` as `on_pass_cmd` (it writes no hand-off to $TTP_RESULT). The hand-off of
  run 6772 has none: the light wake runs `bash /home/smarton/fasth3/data/t1717/job/onpass1717.sh` as its one step.

## Run 6779, 20:10-20:35 PST 12-12: landed, tip job waits on blx04, the steps after it are a script

- **Landed 20:10 PST**: a03c58046a9251c7cee886445dae86053f7c009f on ltx-rt (347da6f53d63 rebased onto b59f548ea540,
  same patch; checks 832 passed, 3 skipped; review task 1727 pass). Pair verdict PASS on blx04 job 658
  (`c4-verdict.txt`; rows and the landing in `/home/smarton/fasth3/data/t1717/ROWS-1717.md`): first audio-ref request
  17.69 -> 12.44 s, warm 12.49-12.54 s, first plain clip 36.34 -> 12.51 s, call 37.4 s, 5 of 5 clips equal by bytes.
- **Tip job (19:25 PST update)**: tree `tree-a03c58046a92`, build `/home/smarton/fasth3/data/builds/7521c0d87053`
  (fasth3-build key of the tip; no cached kernel names it yet, so the first job compiles cold and may exit 7).
  Files (copies here in tt-project/t1717/): `runtip1717.sh` (input checks, then run1717t.sh with
  T1717_WARM=77824:anc,79872:a5 and clips anc-s42,a5-s42), `tipverdict1717.py` (bytes against job 658's after arm,
  device close, dispatch kernel dephash; writes `/home/smarton/fasth3/data/tipjobs/a03c58046a9251c7cee886445dae86053f7c009f.md`
  and `tip-verdict.txt`), `chaintip1717.sh` (up to 3 jobs through chain_job, state `chain-tip.state`, exit code in
  `chain-tip.done`). Launched 20:19 PST: `ttp detach chaintip1717`, rc and log in `tt-project/state/runs/6779/`.
  Until 20:22 PST blx04 refused for sulphur's redeploy window, since 20:23 PST because another FastH3 job runs or
  waits there (one at a time); the chain retries every 60 s, 150 times.
- **After the tip job**: `python3 /home/smarton/fasth3/data/t1717/job/onpass-tip.py` (the hand-off's `on_pass_cmd`).
  PASS only (chain exit 0 and `VERDICT_TIP PASS a03c58046a92` in the verdict and the tipjobs file): it moves line 1 of
  `/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt` from 2e1ce1686eb7 to a03c58046a92 (backup `.bak-1212d`),
  sends `sulphur-note.tmpl` to sulphur (answers its note 73d1287004e9185b; markers in
  `/home/smarton/fasth3/data/t1717/onpass/`), files progress on o671 and writes the done hand-off with the chat
  message to $TTP_RESULT. Anything else: it prints the rows and exits 1; the serve line stays.
  Dry run: `ONPASS_DRY=1 ONPASS_DONE=... ONPASS_VERDICT=... ONPASS_TIPMD=... ONPASS_OUT=<arm folder> ONPASS_TREE=<sha12>`.
- o671: progress filed 20:22 PST. The receipt is not this task's alone (cuts 1 and 4 open: tasks 1709, 1722, 1725).
- No row of `fasth3-rows-owners.json` is this task's: no fasth3-gap-row.
- f201 ledger entry 9754 (folder /home/smarton/fasth3-f201/t1717): closed at 20:30 PST (the staging folder on f201 is removed).

Exact next step if this task wakes with the script's "not passed" output: read `tip-verdict.txt` and the tip job's
`out/last/tip/run.log` (last 20 lines and first error line). Bytes or device close failed: no serve move, no commit
named to sulphur, hand the rows back. Chain exit 6 with no verdict (3 jobs out of time): send one more job with the
kernels now cached (`ttp detach chaintip1717b -- bash job/chaintip1717.sh` after removing `chain-tip.done` and
`chain-tip.state`), same wait.

## Run 6779, 20:31-20:40 PST 12-12: the 20:30 PST update, hand-off waiting

- Coordinator update 20:30 PST: the pair's rows and the commit are in chat c3897f6 and sulphur has a first note
  (2adf67caf4f5df03: our serve line stays 2e1ce1686eb7 until the tip job passes). Left here, in order: tip job on
  a03c58046a92 (blx04, behind task 1707's job; chain chaintip1717 retries the submit), the tipjobs rows file, the
  serve line, the note to sulphur, fasth3-box-hours add, hand back. Light tier. No further audio-ref work here.
- `job/onpass-tip.py` now also runs `fasth3-box-hours add blx04 1717 <load + warm-up + clips seconds>`, its chat
  message leads with the tip check and the serve line (the pair's rows were posted at 20:30 PST), and the note
  template names the first note. Dry run on job 658's after-arm rows: rc 0, note 3240 chars, message 1926 chars.
- Hand-off of this run: `waiting`, retry_when `ttp detach --check .../runs/6779/chaintip1717.rc`, on_pass_cmd
  `python3 /home/smarton/fasth3/data/t1717/job/onpass-tip.py` (PASS: it moves the serve line, sends the note, writes
  the `done` hand-off; anything else wakes the task: follow "Exact next step" of the section above).

## Run 6791, 21:00-21:20 PST 12-12: the wait settled, hand-off done

- Tip job 678 (blx04) on a tree and build of a03c58046a92: VERDICT_TIP PASS. Create 81.6 s; warmup(rungs={77824, 79872})
  359.6 s because the new build (key 7521c0d87053) compiled its kernels inside the call (JIT cache 0 of 2306 hits;
  37.4 s in job 658 with kernels compiled); first plain first+last 12.57 s, first audio-ref request 12.54 s, both equal
  by bytes with job 658's after arm; 0 program misses; clean device close.
  Rows: /home/smarton/fasth3/data/tipjobs/a03c58046a9251c7cee886445dae86053f7c009f.md
- The spec changed while the chain ran (updates of 20:30 and 20:42 PST), so the daemon did not run the on-pass script;
  this run changed it and ran it by hand: the note goes as `ttp note --reply c60b7afbd03d319a` (sulphur's answer to our
  note 2adf67caf4f5df03), with the serve line, the tip job's rows, the call, the padded length per served cell, the
  37.4 s at load and the first plain first+last request 36.34 s -> 12.51 s. Copies: tt-project/t1717/onpass-tip.py and
  sulphur-note.tmpl (the versions before this run: /home/smarton/fasth3/data/t1717/job/*.pre6791).
- Done at 21:05 PST: line 1 of /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt moved 2e1ce1686eb7 -> a03c58046a92
  (backup beside it, .bak-1212*); the reply queued as number 1 in the outbox, to be filed as 28c507e22b929dd8
  (`ttp note --status 28c507e22b929dd8`); text in /home/smarton/fasth3/data/t1717/onpass/sulphur.dry.
- Box hours: the chain had logged job 678 (20:59:51 line, 1296 s submit to end). The script's own line for the same
  job (21:05:24) is set to 000 s in place, same byte length, so the job is counted once.
- Progress on o671 filed by hand at 21:15 PST (the script's own call left no entry). No receipt: cuts 1 and 4 are open
  in tasks 1709, 1722 and 1725.
- result.json of run 6791: done, outcome landed, no_push, cells, self_check. Added by hand after the script: `cells`,
  the queued state of the note, the ErosMax pair that did not run (step 5), the box-hours line.
- Not done, left as follow-ups: the call in sulphur's worker and first-request rows from served workers (LightX2V and
  h3-10eros-max-r2v; no ErosMax pair ran here); a ValueError for a named length with no rung_requests entry; the quad
  padding to 90368. No further audio-ref work starts in this task (20:30 PST update).
- 21:30 PST: the hand-off check `notes-paths` sent the hand-off back: the branch head still held the shelved rung
  80896 code (commit a3e7bfe774d3: pipeline_minimax_h3.py 2 lines, test_policy_minimax_h3.py 16 lines), which no
  pushed commit holds. Reverted on this branch only (the revert commit right before this note); the shelved code stays
  readable as `git show a3e7bfe774d3`. Nothing changes on ltx-rt.
