# Task 1899: Console's LightX2V path (tt-metal main, adapter v1.2) beside ours, per stage

Answer due in the chat by 12:00 PST 12-14 (user message id 5928). Obligation o936. no_push.

## State 08:33 PST 12-14 (run 7414, 3rd compaction)
- FIRST note sent 08:28 PST. Nothing staged or sent to a device yet.
- Console's deployment (tt-inference-server main f5abc7c1070d, copy in tt-project/state/runs/4795/tis/):
  runner tt-minimax-h3-fl2va-lightx2v, 4x8 Galaxy, adapter v1.2, MINIMAX_H3_VAE_OUTPUT=yuv420,
  MINIMAX_H3_TOPOLOGY=linear, no trace/bucket env, no step count in Console's call (on ef845e9eb28a that means 50 steps, see the 10:12 PST state: our driver gives 5), task t2va, dit_fsdp False on BH,
  warmup at creation, export libx264 crf 23 ultrafast (12-05 copy).
- Record of main per stage (task 1205 job 370, blx04, main ef845e9eb28a, adapter v1.3, load 35, not clean):
  clip 2 (start picture, seed 44) call 27.44 s = encoder 13.19, vae_encode 0.08, denoising 9.19 (4 eager forwards),
  vae decode 4.48, audio 0.44; export 0.54. Cold clip 1: 339.9 s.
- Ours as served: device 11.2-11.6 s, server 13.2-14.2 s (f202, 12 Dec); Console 15-17 s created-to-completed.

## Plan (box yyz2-d30u08, broker kit templates/broker-box, BROKER_BOX_QUIET=1, -t at most 600)
- Arm S: tree of ltx-rt tip c1386094baad over build-a29b7b89691c, kit from tt-project/t1893 (drive1893.py, box/r1893.sh)
  with a start-picture kind; served LightX2V env; seeds 44, 42; fresh + 2nd + 3rd clip.
- Arm M: main ef845e9eb28a build from tt-project/worktrees/t1205-main staged as build-main-ef845e9eb28a + tree;
  adapter v1.2 (sha256 c3d4a2cf...) from /home/smarton/models/lightx2v-h3-turbo; driver from t1205/drive_main1205.py;
  env MINIMAX_H3_VAE_OUTPUT=yuv420 MINIMAX_H3_TOPOLOGY=linear MINIMAX_H3_VIDEO_SHIFT=6 MINIMAX_H3_AUDIO_SHIFT=3.
  Job M1 compiles kernels (cold clip was 340 s), job M2 gives fresh + warm rows.
- Records subagents: optimization list (git log merge-base..ltx-rt) and quality rows.
- Table: /home/smarton/fasth3/private/best-timings/CONSOLE-PATH.md. Notes: ROWS console path / TIME console path.

## Next step
Stage copies (detached), write drivers in tt-project/t1899/, send arm S, then arm M.

## State 08:45 PST (after the 5th compaction)
- Order o937 (message 5947) acked 08:36 PST: my timing rows on yyz2-d30u08 carry the 1-minute host load and are marked
  clean: no when it is up; I start no CPU render there; my device jobs stay behind task 1891's and the order's jobs.
- Decisions: both arms run adapter v1.3 (no v1.2 transformer leaf exists anywhere; the adapter is folded into the
  weights before the run, same shapes and same 4 forwards, so it cannot move seconds). No JIT cache copy for main
  (blx04's t1205/jit-main is gone): main compiles its kernels on the box into cache/jit-main, so job M1 may be mostly
  compile and M2 gives the rows.
- Staged on yyz2-d30u08 (ledger entry 10487, expires 12-15): tree-c1386094baad (done), main-ef845e9eb28a + cache/dit-main
  (detached copy `t1899-stage-main`, rc file tt-project/state/runs/7414/t1899-stage-main.rc), t1899/ kit (`stage1899.sh kit`).
- Files: drive1899s.py (arm S, kind `i` = start picture only, test_t1899), drive1899m.py (arm M, Console's create/call
  pattern on main, test_t1899m), box/r1899.sh `<job> <s|m> <plan>`, plan-s1.json, plan-m1.json, rows1899.py.
- Send: `ttp detach --step none t1899-<tag> --idle-ok "waits on the yyz2-d30u08 broker" -- env BROKER_BOX_QUIET=1
  tt-project/harness/templates/broker-box/send.sh run yyz2-d30u08 1899 <tag> 570 "<what>" -- bash
  /mnt/raid/smarton/fasth3-d30u08/t1899/r1899.sh <job> <s|m> <plan>` after device-lint.sh.
- Next: kit staging, lint, send s1; when the main copy is in, m1 then m2; two record subagents (optimization list;
  quality rows and serving seconds); CONSOLE-PATH.md; notes ROWS/TIME; result.json.

## State 09:15 PST (8th compaction: hand-off `waiting`)

- Job s1 (broker job 246) opened nothing: rc 75 after 2 s, the start frame is at `$T/in/frames/ex4-first.png`.
  Fixed in `box/r1899.sh` and both plans, kit restaged. Arm S re-sent as **s1b = broker job 254** (detach
  `t1899-s1b`, queued behind jobs 251-253 at 09:01 PST).
- Main tree copy (`t1899-stage-main`): 2301 MB of about 7 GiB (less the excludes) at 08:58 PST, about 2 MB/s.
- Arm M is sent by `chain-m.sh` (detach `t1899-chain-m`): waits for `t1899-stage-main.rc` = 0, sends m1, then
  m2/m3 while the job before ends rc 7 (stopped on time; m1 compiles main's kernels). Gives up at 10:40 PST.
- Both record reads (optimization list; quality rows, serving seconds, model card) are written out in
  `/home/smarton/fasth3/private/best-timings/CONSOLE-PATH.md` (sections 2-6) with a draft answer on top.
  Section 1's `pending` cells take this task's rows.
- yyz2-c21u08's broker was idle at 08:58 PST and holds the weights and build a29b7b89691c, but no tip tree,
  kit or main tree: stayed on yyz2-d30u08 (both arms on one box).

Next run, in order:
1. `ttp detach --check tt-project/state/runs/7414/t1899-s1b.rc` and `...t1899-chain-m.rc`; logs beside them.
2. Rows: `ssh yyz2-d30u08 '/mnt/raid/smarton/fasth3-d30u08/venv/bin/python -I /mnt/raid/smarton/fasth3-d30u08/t1899/rows1899.py /mnt/raid/smarton/fasth3-d30u08/t1899/out/<job>/results.jsonl'` for s1b, m1, m2 (m3).
   A failed job: last 20 lines of `$T/t1899/jobs/<job>.log` and its first error line before naming a cause.
3. Fill section 1 of CONSOLE-PATH.md (warm rows = c2, c3; fresh = first; seeds 44 and 42; load, AICLK, clean),
   redo the difference column and the answer's second point from the measured rows; reconcile per arm.
4. `ttp note "ROWS console path: ..."`; if arm M has no rows by about 11:15 PST, `ttp note "TIME console path: ..."`
   and answer from the record (task 1205) with that limit named.
5. result.json `done` with `message` = the chat answer (lead with the two answers), `cells`, `no_push`,
   what changed for order o937; `ttp obligation receipt o936 "<evidence>"`; `tp-commit --check`.
6. Ledger entry #10487 (staged trees on yyz2-d30u08, expires 12-15): undo it once the rows are in, then
   `ttp machines change close 10487`.

09:05 PST: s1b rows read while it ran (also in CONSOLE-PATH.md section 1): first 23.77 s; c2 warm 11.08 s =
text encode 0.37 + forwards 9.18 (2.34, 2.27, 2.28, 2.28) + sound 0.06 + decode 1.38 + 0.09 outside; load 6.6, AICLK 1350.
The times in the section above named 09:15 PST were written at 09:02-09:04 PST.

## State 10:08 PST (run 7453, after its 1st compaction)
- Arm S done: job s1b (broker job 254) rc 0; all rows are in section 1 of
  `/home/smarton/fasth3/private/best-timings/CONSOLE-PATH.md` (warm clip 10.78-10.82 s, c2 with
  a real text encode 11.08 s, fresh first clip 23.77 s, export 0.265 s).
- Arm M: job m1 (broker job 268) failed rc 1 in 27 s: `AssertionError: trace_audio requires
  bucket_denoise` (main's pipeline_minimax_h3.py:831). Cause: drive1899m.py passed
  `trace_denoise=False, bucket_denoise=False`, which pins main's bucketed path; Console's runner
  passes None for both (4x8 preset's dynamic-length eager path). Fixed (commit c817d8cd1bb9),
  kit restaged. After job 268 the broker ran its own health gate (jobs 269-272, a reset by the
  broker, hold ended 10:03 PST): not a reset of ours.
- Re-sent 10:05 PST: detached chain `t1899-chain-m3` in run 7453 (m1 = broker job 273, then m2,
  m3 while rc 7; deadline 11:20 PST). `t1899-chain-m2` was my own mis-start (it waited on
  blx04's occupancy; stopped by its pid before it sent anything).
- Next: rows of m1/m2 with rows1899.py (line in the 09:15 state), fill the `M this job` column
  of section 1, redo the difference column and the answer's 2nd point, `ROWS console path:`
  note, result.json with the chat answer, `ttp obligation receipt o936`, box-hours per job,
  undo and close ledger entry 10487.
- If arm M has no warm row by 11:15 PST: `TIME console path:` note and the answer from the
  task 1205 record (27.44 s warm call, blx04, load 35) with that limit named.

## State 10:12 PST (run 7453, after its 2nd compaction)
- Broker job 273 (m1 re-sent) ran 50 steps: ef845e9eb28a's `MiniMaxH3TurboPipeline.__call__` takes
  `num_inference_steps=None` and, for a plain Turbo adapter, keeps the base default of 50
  (pipeline_minimax_h3_turbo.py:142-149, pipeline_minimax_h3.py:2188). Console's runner passes no step
  count and says its main defaults it to the adapter's: it is written against a later main. Job 273's
  rows are not arm M rows; it only fills `cache/jit-main` with main's kernels.
- Fixed: drive1899m.py passes `num_inference_steps=5` (4 forwards), commit 7c1d6ef77768, kit restaged
  10:10 PST before job 273 ended, so the chain's m2 runs the fixed driver. Check in m2's log that the
  pipeline line says 5 steps.
- CONSOLE-PATH.md: section 1's preamble and the s1b line are corrected; the `M this job` column, the
  difference column, the draft answer, the state line and Limits still wait on m2's rows.

## State 10:18 PST (run 7453): waiting on arm M job m2 (broker job 275)
- Job 273 (m1, 50 steps, not used as rows) ended on the broker's 570 s limit with SIGTERM handled
  (`stopped`, rc 7, no results.jsonl): 49 forwards in 2 min 35 s (steady 2.51 s a step by the progress
  bar, eager), first picture decode 38.52 s with kernel compiles, then the eager sound decode was still
  compiling kernels (about 150 a minute for 2 min 15 s) when it was stopped. 1649 kernels built into
  `cache/jit-main`; the rest of the sound decode's kernels compile in m2's first clip.
- The chain (`t1899-chain-m3`, pid 1594423, log and .rc in run 7453) sent m2 at 10:15:22 PST = broker
  job 275, queued behind task 1891's job 274 (started 10:15:25 PST, at most 570 s). m2 runs plan-m1.json
  with the fixed driver (5 steps): first clip of a fresh worker, c2, c3 (seed 44, c3 exported), c4, c5
  (seed 42). rc 0 ends the chain; rc 7 sends m3 (same plan, warm kernels).
- CONSOLE-PATH.md: `S this job` column filled; `M this job` and the difference column wait on m2.
- On wake:
  1. `grep -a CHAIN tt-project/state/runs/7453/t1899-chain-m3.log`; on the box check m2's log line
     "... steps, anchors" says 5 steps:
     `ssh yyz2-d30u08 'tr "\r" "\n" < /mnt/raid/smarton/fasth3-d30u08/t1899/jobs/m2.log | grep -a "steps, anchors" | head -2'`
  2. rows: `ssh yyz2-d30u08 '/mnt/raid/smarton/fasth3-d30u08/venv/bin/python -I /mnt/raid/smarton/fasth3-d30u08/t1899/rows1899.py /mnt/raid/smarton/fasth3-d30u08/t1899/out/m2/results.jsonl'`
     (m3 the same if m2 stopped on time). A failed job: its last 20 log lines and first error line.
  3. Fill `M this job` and the difference column of section 1, reconcile M, redo section 2's seconds
     where the pair sizes them (text encode, picture decode, sound decode, forwards, export), the
     answer's 2nd point, the state line and Limits (v1.3 on both arms; main at ef845e9eb28a with the
     step count given; job 273 not used).
  4. `ttp note "ROWS console path: ..."`; no warm M row by 11:15 PST: `ttp note "TIME console path: ..."`
     and answer from the task 1205 record (27.44 s warm call on a loaded blx04) with that limit named.
  5. result.json `done`: `message` = the chat answer (draft below), `cells`, `no_push`;
     `ttp obligation receipt o936 "<evidence>"`; `tp-commit --check`; undo and close ledger entry 10487
     (or leave it to its expiry 12-15 and say so).

### Draft of the chat answer (fill the M figures)
1. Fastest served model with passing quality: by your bar (level with or better than Console's LightX2V
   on every line, message 5154; read from figures by task #1745, no person watched a row) none of our
   served rows passes every line. Fastest per job kind, 10 s 1344x768, device seconds:
   - Start picture: LightX2V 4 steps, 10.8 s (10.78-10.82 s again today). Misses one line: brightness
     against the start picture (+2.45 grey against the authors' +1.05).
   - Text: LightX2V 4 steps, 10.48 s; worse on background, imaging and pulse. ErosMax two-pass, 13.43 s,
     is the only row level or better on every line that reads.
   - First + last: ErosMax stream, 9.24-9.59 s, worse on brightness, detail, last frame and pulse;
     LightX2V, 11.76 s, misses brightness and last frame only.
   - Voice: LightX2V, 12.45-12.86 s; the man's voice sits at the 0.68 bar, the woman's misses it.
2. Optimizations against Console's LightX2V, same clip, same box, today: main <M total> s, ours 10.8 s.
   Per stage (main | ours): text encode, picture encode, 4 forwards, sound decode, picture decode,
   export, fresh first clip. Then: what is off in the served LightX2V row (LoFi 1.04 s, Sol 2.6 s, low-res
   first forwards), serving totals (ours 13.6-15.3 s, Console's 15.1-17.1 s created to completed),
   the gap to 8.0 s (2.8 s over; the forwards are 9.2 of the 10.8 s), limits (v1.3 on both arms; main
   at ef845e9eb28a).

## State 10:50 PST (run 7460): both arms measured, the table filled, arm mf (job 285) in the queue

- Arm M has rows: job m2 = broker job 275 (rc 0) and its repeat job m1 = broker job 276 (rc 0; the
  chain sent the same job twice). Warm call 12.44-12.68 s, forwards 10.08-10.25 s (2.47-2.51 s each),
  sound decode 0.40-0.47 s, picture decode 1.39-1.46 s, text encode 0.28-0.31 s, picture encode
  0.15-0.18 s, export 0.63-0.77 s. Arm S (job 254): 10.78-10.82 s (11.08 s on a new prompt).
  Difference 1.6-1.9 s a clip on a repeated prompt and picture; the stages add up to it within 0.02 s.
- Task 1205's 27.44 s on main was a first clip of a fresh worker: wrong for a warm one.
- Sent: `FIRST console answer:` (10:42 PST). Obligation o936: progress recorded.
- Arm mf = main with `MINIMAX_H3_DYNAMIC_LENGTH=0` (r1899.sh arm `mf`, chain-mf.sh): broker job 285,
  queued 10:37 PST behind job 284. It splits the forwards' 0.9-1.0 s into "fixed length" and the rest.
- The table: `/home/smarton/fasth3/private/best-timings/CONSOLE-PATH.md`; open tokens in it until mf
  is read: `STATE-LINE`, `ANSWER-SPLIT`, `FORWARD-SPLIT`, `AB-GAP`.
- Next: read `out/mf1/results.jsonl` with rows1899.py, fill the tokens, `ROWS console path:` note,
  obligation receipt, result.json (status done, message = the chat answer) before 12:00 PST.

## State 10:57 PST (run 7460, after the 3rd compaction)
- Arm mf read (broker job 285, rc 0, 172 s, out/mf1/results.jsonl): main with `MINIMAX_H3_DYNAMIC_LENGTH=0`, warm call
  12.22-12.50 s, forwards 10.14-10.36 s (same as arm M's 10.08-10.25 s), sound decode 0.06 s (arm M 0.40-0.47 s).
  So the fixed-length switch gives main 0 s on the forwards and 0.34-0.41 s on the sound decode; the forwards'
  0.90-0.99 s is between the trees. Table for it is in CONSOLE-PATH.md section 1.
- Arm sa sent 10:55 PST: ours with `MINIMAX_H3_ADALN_PRECOMPUTE=0` (new `sa` case in box/r1899.sh, plan-s1.json),
  broker job 292, detach `t1899-sa1` (rc file tt-project/state/runs/7460/t1899-sa1.rc). It splits the forwards'
  difference: sa minus S = the AdaLN tables kept on the device. Read:
  `ssh yyz2-d30u08 '/mnt/raid/smarton/fasth3-d30u08/venv/bin/python -I /mnt/raid/smarton/fasth3-d30u08/t1899/rows1899.py /mnt/raid/smarton/fasth3-d30u08/t1899/out/sa1/results.jsonl'`
- Still open, in this order: tokens in CONSOLE-PATH.md (STATE-LINE, ANSWER-SPLIT, FORWARD-SPLIT, AB-GAP), SPLIT in
  scratch/msg.md, MFLINE in scratch/rows-note.txt, send the `ROWS console path:` note, box hours for job 292,
  `ttp obligation receipt o936`, scratch/extra.py (SPLIT_SUMMARY, LEDGER) then scratch/mkresult.py -> result.json.
  Nothing waits past 11:40 PST; the answer is due 12:00 PST.

## State 11:12 PST (run 7460, final)

Done. All four arms are measured on yyz2-d30u08 through its broker; nothing is running or queued for this task.

- Arm sa (ours with `MINIMAX_H3_ADALN_PRECOMPUTE=0`, broker job 292, rc 0, 246 s, ended 11:04 PST, host load
  13.9-18.8): warm call 10.76-10.83 s (new prompt 11.06 s), forwards 9.17-9.28 s (2.26-2.29 s each), sound
  decode 0.06 s, decode 1.38-1.39 s. Its log has no "adaLN tables: wrote" line and its frames differ from arm
  S's, so the switch took effect. Level with arm S (10.78-10.82 s, forwards 9.18-9.25 s): the AdaLN tables give
  0 s on this clip.
- So neither switch (fixed length: arm mf, job 285; AdaLN tables: arm sa, job 292) explains the forwards'
  0.19-0.22 s a forward against main. It sits in the other changes between the trees (kernels and attention
  of build a29b7b89691c, pipeline of c1386094baad). Not split: named as the follow-up in the hand-off.
- Table: `/home/smarton/fasth3/private/best-timings/CONSOLE-PATH.md` (State line 11:07 PST; section 1 has the
  arm mf and arm sa tables). Chat answer: `scratch/msg.md` (in result.json `message`), with a "Missing" list.
- Notes sent: FIRST console path (08:28 PST), FIRST console answer (10:42 PST, and again at 11:08 PST with the
  'missing:' part the coordinator ordered at 11:00 PST), ROWS console path (11:08 PST).
- For the order of message 6015 (yyz2-d30u08 reported down since 10:28 PST): no job went to yyz2-c21u08 (chip
  out). yyz2-d30u08 took every job: 275, 276, 285 and 292 ended rc 0 there after 10:28 PST on 32 chips at
  1350 MHz.
- Box hours: jobs 246, 254, 268, 273, 275, 276, 285 and 292 are in
  `/home/smarton/fasth3/data/box-hours/2026-12-14.tsv`.
- Ledger entry 10487 (staged trees on yyz2-d30u08) stays to its expiry on 12-15.
- Texts are rebuilt with `bash scratch/refill.sh scratch/sa.txt`, then `python3 scratch/extra.py scratch/sa.txt`
  and `scratch/mkresult.py`.

Next step: none in this task. The follow-up (split the forwards' difference: main's Python over our build, or
the reverse, beside arm S in one job) is in the hand-off.
