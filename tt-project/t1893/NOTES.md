# Task 1893: fresh-input seconds per stage on yyz2-d30u08 (order 5886, o933)

State 06:56 PST 12-14 (run 7393, after the 3rd compaction): reading done, nothing sent yet.

## Told times
Flash rows about 08:15 PST, full table and kit change about 10:00 PST (order due 10:30 PST).

## Plan (at most 5 broker jobs, each <= 570 s, BROKER_BOX_QUIET=1, through templates/broker-box/send.sh)
1. Job f1: Flash t2va process, 4 forwards, tree-bd5ff4ccf50e over build-a29b7b89691c: text kind and first+last kind;
   per kind warm x2, warm timed, fresh, repeat, repeat2, fresh prompt of a seen length.
2. Job f2: Flash ref2va process (as served: MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0; voice split on by tree default):
   first+last+voice warm, fresh (in-B pictures + voiceB-ref.wav + new prompt), repeat, repeat2, voice-only-new.
3. Job l1: LightX2V first+last (driver from tt-project/t1857/drive1857.py).
4. Job e1: ErosMax stream recipe 4 small + 2 full, first+last, new start picture (t1856 kit on the box).
5. Spare.

## Driver
tt-project/t1893/drive1893.py = copy of tt-project/t1842/drive1842.py + stage marks (wrappers around pm.<name> and
pipeline methods, no model code change) + fresh/repeat/repeat2 clips. Box script from t1842/job1842.sh's run line,
without its flock and holders loop. Box folder /mnt/raid/smarton/fasth3-d30u08/t1893 (needs job.env, ledger entry).

## Facts found
- Prompt cache (_encode_request_prompt): run 1 encodes, run 2 encodes + reads back, run 3+ reuses (upload only).
  Keyframe cache reuses from run 2. So the kit's warm rows (3rd+ run) carry no text or picture encode.
- R2 rows (t1868, a4 = Flash first+last 4f): first clip of a process 25.6 s, 2nd 10.52 s (encoder 0.42 s),
  timed 10.22-10.29 s (encoder 0.03 s, vae_encode 0.005 s). c4 (voice): 30.3 / 11.56 / 11.13-11.20 s.
- Inputs on the box (ours): $S/in/voice (man; warm set), $S/in/pics = $T/t1857/in-A (cat garden), $T/t1857/in-B
  (cat old town), voices $T/t1749/in/voiceB-ref.wav (6.75 s), voiceA-2nd.wav (6.08 s). No copy needed for Flash.

## Next step
Write drive1893.py and the box script, stage $T/t1893 (ledger entry), send job f1 with ttp detach + send.sh run.

## State 07:02 PST 12-14 (run 7393, after the 4th compaction)
Done: reading (kit send.sh/job.sh/quiet.sh, drive1842.py, job1842.sh, pipeline at bd5ff4ccf50e), driver design. Nothing sent yet.
Driver design (driver only, no model code): `drive1893.py` = drive1842.py's frame (imports, `_serve_ladder`, `_host`, `_fail`,
create_pipeline call, on_event, test entry) + a plan file (env `T1893_PLAN`: `sets` name -> prompt/first/last/voice, `clips` list of
kind/set/seed/sync) + marks: `_mark(name, fn, sync)` wrappers (inclusive s, self s, calls) set with setattr on the pipeline
(`_encode_request_prompt`, `_encode_prompt_device`, `_build_presentation`, `_build_ref2va_presentation`, `_prepare_text_encoder`,
`_prepare_vision_tower`, `_encode_request_keyframes`, `_encode_keyframes`, `_prepare_audio_encoder`, `_build_schedulers`,
`_prepare_transformer`, `_select_bucket`, `_before_denoise`, `_device_metadata`, `_release_traces_for_recapture`,
`_condition_video_buffer`, `_set_sol_attention`, `_adaln_segment`, `_before_step`) and on module names `pm.<name>`
(`prepare_keyframe_image`, `prepare_references`, `encode_references`, `build_packed_sequence`, `build_ref2va_packed_sequence`,
`build_slot_routing`, `draw_request_latents`). First `_before_step` of a clip = forward 1 starts: snapshot = time before forward 1.
Sync flag per clip (`ttnn.synchronize_device` at stage ends); marks' own cost = warm_sync minus warm_timed.
Prompt cache: run 1 encode, run 2 encode + readback, run 3+ reused -> each fresh job runs 3 times (fresh, repeat, repeat2).
Keyframe cache: reused from run 2. Voice content is not in the prompt key.
Job 1 (Flash t2va process, T1809_FORWARDS=4): text: warm x2, warm_timed, warm_sync, fresh, repeat, repeat2, fresh_nosync, fresh_len;
first+last: the same with in-B pictures fresh, in-A for fresh_nosync. Job 2 (Flash ref2va process, MINIMAX_H3_LOWRES_STEPS=0
H3_SOL_ATTN=0): the same with voiceB-ref.wav fresh, voiceA-2nd.wav as fresh_voice. Job 3 LightX2V first+last (drive1857.py base),
Job 4 ErosMax stream recipe (t1856 kit), Job 5 spare.
Next step: write drive1893.py whole, plan JSONs, job1893.sh (job1842.sh's run line, no flock, heartbeat, quiet gate/mark), read1893.py;
py_compile; tp-commit; stage $T/t1893 on yyz2-d30u08 (+ ledger entry); send Job 1 quiet through send.sh under ttp detach.
Obligation o933: `ttp obligation progress o933 "<evidence>"` at each job; receipt when table + kit + note exist.

## State 07:16 PST (6th compaction)
- Written: harness `templates/broker-box/stage_marks.py` (the marks as a kit module: install(pm, pipeline, mesh), clip_start(sync), clip_end()); not committed yet (harness repo, add by name).
- drive1893.py on disk is still the copy of drive1842.py: rewrite whole, importing stage_marks from beside itself.
- Design: plan JSON (sets + clips with kind/tag/set/seed/sync/export); each fresh job run 3 times (fresh, repeat, repeat2: prompt cache reuses from run 3, keyframe cache from run 2); warm_timed (sync off) vs warm_sync (sync on) prices the syncs; fresh_nosync on other new inputs = true unsynced fresh total.
- Quiet: driver calls `bash $QUIET_SH gate` after the load and `mark start` / `mark end` around each non-warm clip (QUIET_SH, QUIET_DIR, QUIET_TAG passed through env -i).
- Box script box/r1893.sh = t1868 r2.sh frame + job1842.sh run line (no flock, no holders check), folder $T/t1893.
- Reader: kit `templates/broker-box/fresh_rows.py` prints per kind the fresh row beside the warm row, gap to 8.0 s, stage split.
- Next: write drive1893.py, plan-j1.json, plan-j2.json, box/r1893.sh, fresh_rows.py; py_compile; commit; stage on the box (+ ledger entry); send Job 1 quiet under ttp detach.

## State 07:35 PST 12-14 (run 7393 hand-off: waiting on broker job 219)

Done:
- Kit change committed in the harness repo: cf5b9c79 (`templates/broker-box/stage_marks.py`, `fresh_rows.py`;
  send.sh, job.sh, quiet.sh untouched). `fresh_rows.py <results.jsonl>` prints per kind `FRESH kind=...` (fresh and
  warm seconds, gap to 8.0 s for both), the stage split before forward 1, the reconcile lines and `FRESH_JSON {...}`.
- Driver, plans, box script: fasth3-opt 4be7d1a50d0a (`drive1893.py`, `plan-j1.json`, `plan-j2.json`, `box/r1893.sh`).
- Box folder `/mnt/raid/smarton/fasth3-d30u08/t1893` staged (job.env copied from t1868: TT_METAL_HOME only; the six
  files, sha256 equal to ours); ledger entry #10455 (expires 2026-12-21).
- o933: progress recorded 07:31 PST. No receipt yet. TIME note sent 07:33 PST (Flash text/fl rows about 08:10 PST,
  voice about 08:40 PST, table about 10:00 PST).
- Job 1 sent 07:32 PST: broker job 219 on yyz2-d30u08 (tag j1, quiet, 570 s), queued behind task 1891's hang job
  218 (g2). Detached as `t1893-j1`: log and rc in `tt-project/state/runs/7393/t1893-j1.{log,rc}`; local broker state
  `tt-project/t1893/broker/j1.*`. Broker jobs used: 1 of 5.

Next (in order):
1. `tail -n 60 tt-project/state/runs/7393/t1893-j1.log` (or `send.sh collect yyz2-d30u08 1893 j1`): the QUIET row
   (clean: yes|no, loads, aiclk), the `FRESH kind=text` / `FRESH kind=fl` blocks, the code (0 all clips, 7 stopped on
   time, other = failed: quote the last 20 lines and the first error line).
   On the box: `$K/out/j1/setup.jsonl` (`marks_missing`: any name there has no bucket; say so), `$K/out/j1/results.jsonl`,
   `$K/jobs/j1.log`.
   Unknowns this first job answers: does pytest find conftest and the driver outside the tree; do all mark names exist;
   do 18 clips fit 570 s (if code 7 before the fl kind: send the fl kind alone as its own job with a plan of clips 10-18).
2. `ttp note "FIRST fresh input: ..."` with the text kind's row.
3. Job 2 (after a non-zero end wait 4 min for the broker's hold; check `ssh yyz2-d30u08 tt-device-mcp status | head`
   that task 1891's chain has no job waiting):
   `ttp detach --step none t1893-j2 --idle-ok "waits on the yyz2-d30u08 broker" -- env BROKER_BOX_QUIET=1 /home/smarton/fasth3/tt-metal/tt-project/harness/templates/broker-box/send.sh run yyz2-d30u08 1893 j2 570 "Flash first+last+voice, fresh beside warm" -- bash /mnt/raid/smarton/fasth3-d30u08/t1893/r1893.sh j2 plan-j2.json ref`
4. Jobs 3 and 4 (LightX2V first + last; ErosMax stream recipe 4 small + 2 full, new start picture): not written yet.
   Start from `tt-project/t1857/drive1857.py` (box `$T/t1857/drive1857.py`, `tt-project/t1868/box/box1868r4.sh`) and
   the ErosMax kit `bash $T/bin/job1856.sh run <name> <left> <name> <procs file>`; reuse stage_marks.install and the
   same row fields so fresh_rows.py reads them. At most 5 broker jobs in all.
5. Table `/home/smarton/fasth3/private/best-timings/FRESH-INPUT.md` (spec step 5; ab-check rows; the marks' sync cost
   as a bucket; differences to a served job; 6 forwards: same stages before forward 1, no run; what is not measured).
6. `ROWS fresh input:` notes (parts under 1500 characters); `ttp note --reply e507442db34a726d` to ltx-rt-mac
   ([Authored by AI], check the exit code, keep the id); `ttp obligation receipt o933 "<evidence>"`;
   `tp-commit --check`; result.json with `message` for the chat.

## State 07:55 PST 12-14 (run 7407, after the 3rd compaction)

Done: jobs 1 and 2 (2 of 5 broker jobs). Rows in `tt-project/t1893/out/j1` and `out/j2` (results.jsonl, setup.jsonl).
Box: yyz2-d30u08, tree bd5ff4ccf50e, build a29b7b89691c, chip clock 1350 MHz x32 at start, 1256-1350 at end.

- Job 1 = broker job 219 (07:32:56-07:37:06 PST, rc 0), Flash t2va process, 4 forwards dense. Quiet row:
  load 3.68 -> 6.65, 9 of 14 clips clean, `clean: no` (text warm/fresh rows not clean; fl warm/fresh rows clean).
  - text: fresh 10.05 s (gap to 8.0 s +2.05) | warm 9.85 s (+1.85) | new input +0.20 s. Before forward 1
    (fresh / repeat / repeat2 / warm): 0.419 / 0.378 / 0.162 / 0.157; text encode 0.199 / 0.213 / 0.003 / 0.008
    (device; the prompt copy is uploaded from run 3); conditioning 0.104 / 0.051 / 0.048 / 0.050; other 0.11.
    Seen token count, new text: 10.06 s (text encode 0.203): new content costs the same as new length.
  - first+last: fresh 10.82 s (+2.82) | warm 10.30 s (+2.30) | new input +0.52 s. Before forward 1: 0.761 / 0.584 /
    0.238 / 0.221; text encode 0.393 / 0.407 / 0.020 / 0.020 (vision tower 0.078 + text encoder 0.244); picture read
    0.03 (host, every clip); picture VAE encode 0.164 / 0.005 (device; reused from run 2); conditioning 0.063 / 0.035 /
    0.074 / 0.049; other 0.11.
  - Reconcile (fresh, no syncs): text 10.05 = 0.39 + 4 forwards 8.20 + audio 0.06 + video decode 1.38 + rest 0.01;
    fl 10.82 = 0.74 + 8.62 + 0.06 + 1.39 + 0.02. Marks' syncs +0.03-0.04 s a clip. Export 0.28 s.
  - First clip of a kind in the process: first fl clip 14.10 s (pre 3.70: prompt encode 1.96, keyframe encode 1.46
    with the VAE encoder load and program cache misses), second 10.68 s. Looks like serving's f302 "fresh" 13.4 s.
- Job 2 = broker job 221 (07:44:12-07:47:08 PST, rc 0, 177 s), Flash ref2va process, first+last+voice,
  MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0. Quiet row: load 7.91 -> 9.59, 1 of 8 clips clean, `clean: no`: every
  voice row is NOT clean (host load 7-11).
  - fresh 11.86 s (+3.86) | warm 11.22 s (+3.22) | new input +0.64 s. Before forward 1: 0.990 / 0.678 / 0.247 /
    0.269; text encode 0.454 / 0.473 / 0.027 / 0.045; picture read 0.031; picture VAE encode 0.159 / 0; voice 0.126 /
    0.015 (voice_encode 0.111 device, read_voice 0.015 host every clip); conditioning 0.097 / 0.042 / 0.043 / 0.056;
    other 0.12. New voice alone: clip 11.28 s = +0.06 s over warm (matches our earlier row).
  - Reconcile fresh (no syncs): 11.86 = 0.93 + 4 forwards 9.46 + audio 0.06 + video decode 1.38 + rest 0.02.
  - First clip of the process 27.68 s (pre 7.18), second 11.58 s.
- LightX2V first+last as served = adapter `minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16` on the Turbo pipeline, task
  t2va with image= / last_image= (memory fact, message id 5233), NOT the ref2v adapter of tasks 1857/1868.
- ErosMax stream recipe = v1t (comfy_pruned), load env of `$T/bin/job1856.sh` lines 190-199, request keys
  MINIMAX_H3_PROMPT_KEYFRAMES=0 MINIMAX_H3_SAMPLER=lcm MINIMAX_H3_LOWRES_SCALE=2/3 MINIMAX_H3_LOWRES_UPSCALE=learned
  MINIMAX_H3_REFINE_STEPS=2 MINIMAX_H3_LOWRES_STEPS=4, num_inference_steps 5 (from `$T/in/t1856/drive1856.py`); do
  not set MINIMAX_H3_PROMPT_REUSE.

Next: (a) T1893_MODEL switch in drive1893.py (flash | lightx2v | erosmax), 4th arg of box/r1893.sh, plan-j3.json
(LightX2V) and plan-j4.json (ErosMax), stage on the box with sha256 check; (b) send j3 then j4 when task 1891's chain
has nothing waiting; (c) the table, the ROWS notes, the note to ltx-rt-mac, the o933 receipt, result.json.
Told times: voice row 08:40 PST, table and kit 10:00 PST. Run 7407 ends about 09:38 PST: hand off by 09:08 PST.

## State 08:02 PST 12-14 (4th compaction)
- drive1893.py: T1893_MODEL flash | lightx2v | erosmax, T1893_ADAPTER, plan-level `request_env` set per clip (popped at load and after each clip). box/r1893.sh: 4th argument is the model.
- plan-j3.json (LightX2V first+last as served: fl2v v1.3 adapter on the Turbo pipeline, t2va, Sol attention and low-res stage off) and plan-j4.json (ErosMax v1t stream recipe, two passes 4 small + 2 full, new start picture on the fresh clip) written; 9 clips each.
- Next: stage drive1893.py, r1893.sh, plan-j3.json, plan-j4.json on yyz2-d30u08 (sha256 check); send j3 (`r1893.sh j3 plan-j3.json fl lightx2v`), then j4 (`r1893.sh j4 plan-j4.json fl erosmax`), each when task 1891's chain has nothing waiting; voice-row chat note (told 08:40 PST); FRESH-INPUT.md; ROWS notes; note to ltx-rt-mac; o933 receipt; result.json.
- Broker jobs used: 219 (j1), 221 (j2). 3 left of 5.

## State 08:07 PST 12-14 (5th compaction)
- Job 3 (LightX2V first + last as served) = broker job 225, sent 08:02 PST through detach name t1893-j3b (rc file state/runs/7407/t1893-j3b.rc). The first send (t1893-j3) got an empty broker answer and used no job.
- Chat: FIRST note 07:44 PST, "ROWS fresh input 1/3" (voice row) about 08:01 PST. o933 progress last at 08:04 PST.
- Table draft written: /home/smarton/fasth3/private/best-timings/FRESH-INPUT.md with Flash text / first + last / voice rows, ab-check, cuts. It still holds the placeholders @@ROWS34@@ @@STAGES34@@ @@ADDS34@@ @@DIFF34@@ @@NOT34@@ for the LightX2V (job 3) and ErosMax (job 4) rows: fill them, none may stay.
- Next: collect job 3 (out/j3/{results,setup}.jsonl on the box, quiet row `grep t1893-j3 $T/quiet/rows.log`, copy to private/best-timings/fresh-input/j3-*.jsonl), o933 progress, box-hours; send job 4 (ErosMax stream recipe: `r1893.sh j4 plan-j4.json fl erosmax`, tag j4, 570 s) when task 1891 has nothing queued; fill the table; ROWS 2/3 and 3/3; note to ltx-rt-mac with `ttp note --reply e507442db34a726d`; o933 receipt; result.json.
- Broker jobs used: 219, 221, 225 (3 of 5).

## State 08:18 PST 12-14 (6th compaction)
- All four broker jobs done, rc 0: 219 (Flash text + first+last), 221 (Flash first+last+voice), 225 (LightX2V first+last), 230 (ErosMax stream recipe 4 small + 2 full, first+last). 1 spare job, not needed.
- Rows: /home/smarton/fasth3/private/best-timings/fresh-input/j{1,2,3,4}-{results,setup}.jsonl; reader `python3 -I tt-project/t1893/read1893.py <results.jsonl>`.
- Headline (fresh | warm | gap to 8.0 s): Flash text 10.05 | 9.85 (+2.05 / +1.85); Flash first+last 10.82 | 10.30 (+2.82 / +2.30); Flash first+last+voice 11.86 | 11.22 (+3.86 / +3.22); LightX2V first+last 12.37 | 11.76 (+4.37 / +3.76); ErosMax stream first+last 8.85 | 8.35 (+0.85 / +0.35).
- ErosMax job 230 stages before forward 1 (fresh / repeat / third run / warm): sum 0.772 / 0.458 / 0.315 / 0.294; text 0.203 / 0.197 / 0.003 / 0.003; picture read+prep 0.072 / 0.069 / 0.069 / 0.069; VAE encode 0.249 / 0.007 / 0.007 / 0.008; conditioning 0.096 / 0.064 / 0.086 / 0.078; other 0.151 / 0.12 / 0.149 / 0.137. Forwards 6.46 fresh vs 6.39 warm, between passes 0.43 vs 0.40. Quiet row: load 7.99 -> 6.16, chip clock 1350 both ends, 4 of 7 clips clean.
- Table /home/smarton/fasth3/private/best-timings/FRESH-INPUT.md: Flash and LightX2V filled; ErosMax placeholders @@ROWS4@@ @@STAGES4@@ @@ADDS4@@ @@DIFF4@@ @@NOT4@@ left, plus section 4 (first clip of a kind) and section 5 (ab-check) rows for LightX2V and ErosMax.
- Sent: FIRST (07:44), ROWS 1/3 (08:01), ROWS 2/3 (08:13). o933 progress recorded up to job 3.
- Next: o933 progress for job 4; fill the table; ROWS 3/3; note to ltx-rt-mac (`ttp note --reply e507442db34a726d`, draft scratch/note-ltx-rt-mac.txt, fill @@L34@@ and @@JOBS@@); o933 receipt; tp-commit --check; result.json (done, no_push).

## State 08:40 PST 12-14: done
- Table filled (no placeholders): /home/smarton/fasth3/private/best-timings/FRESH-INPUT.md, with serving's figures of today (its note 980baf118156f152, coordinator update 08:15 PST) beside ours and cuts 1-8.
- ROWS 3/3 sent; note to ltx-rt-mac sent as b8a90d950eae3161 (text: scratch/note-ltx-rt-mac.txt); o933 progress for job 4 and the receipt recorded.
- Nothing runs on the box for this task; 4 of 5 broker jobs used. Nothing on ltx-rt (no_push).
- Left: result.json only.
