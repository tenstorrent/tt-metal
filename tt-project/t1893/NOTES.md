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
