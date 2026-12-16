# Task 1949: voice encoder's time split on the served one-pass voice form

State at 01:10 PST 2026-12-16 (run 7808, 5 compactions). Chain started 01:07 PST: `ttp detach t1949-chain`
(pid 1894127; log and rc in `state/runs/7808/t1949-chain.{log,rc}`), running
`/home/smarton/fasth3/data/t1949/job/chain1949.sh tm1 time1:p1:v18,v1:2:<voiceB>:plan=w,w,a,a,a,b`. Its gate waits
(2-minute looks, 45-minute cap) while a chain or job of task 1946 or 1947 is up; then it submits through
blx04-submit.sh (device-lint inside), posts the FIRST note itself, and a late note at 02:30 PST if no job id.
State file `/home/smarton/fasth3/data/t1949/tm1.state`, done file `tm1.done`, steps `chain-steps.log`,
job folder `/home/smarton/fasth3/data/t1949/out/time1-j<job>/{plain,voice8,voice}/rows.jsonl`.
Kit done and staged in `/home/smarton/fasth3/data/t1949/job/`: run1949.sh, chain1949.sh, blx04-submit.sh,
drive1949.py, env1949.yaml, unset.inc (collect-only check passed; killscan flags only the gate's look-only pgrep).
NOT done: time1949.py (still the split form's logic; rewrite for one pass), rowsnote1949.sh (job folder
`time1-j*`, drop the c21u08 branch), obligation o966 progress (send once a job id exists), step 3 code read,
step 2 test ids, speaker measure on yyz2-c31u02 (label e1949a), note to sulphur, hand-off.
No code change, no landing so far.

## Orders in force
- Spec: one blx04 broker job, arms plain (t2va, first + last), voice split off, voice split on; one pass 8 forwards
  (`num_inference_steps=9`, `MINIMAX_H3_PROMPT_KEYFRAMES=1`), plan `w,w,a,a,a,b`, seeds 42-44.
- Coordinator 00:52 PST: tasks 1946 and 1947 go first on blx04; look every 2 min before a submit, at most 45 min.
- Coordinator 00:56 PST (obligation o966): every arm on the same padding ladder, the one serving sets; each seconds
  row carries rows packed and rows padded; whole-clip row is voice minus plain on equal padding; FIRST note names the
  ladder and where serving sets it; a new-time note if the job cannot start by 02:30 PST. `ttp obligation progress
  o966 "<evidence>"` every 2 h, `ttp obligation receipt o966` once the rows are delivered.

## Found from code (no run yet)
1. Step 2: the tree default is already on. `MINIMAX_H3_AUDIO_T_SHARD` is a load-time key; the Blackhole 4x8 preset has
   `audio_t_shard: True`, only Flash keeps it off on 4x8. Since 6e3ab229be9b every non-Flash ref2va load on 4x8 has
   the split on unless the key says 0. Serving's pin (`ltx_server/config.py:2464`) is what holds it off. The key
   being load-time, the tree cannot turn it on for one-pass cells and off for split cells of one loaded model.
2. Step 3, sound decode: task 1942's +0.34 s is the driver's, not the form's: drive1942.py set
   `pipeline.trace_audio = False` in the voice process (untraced decode 0.39 s against 0.06 s traced). Serving keeps
   `trace_audio` on for its ref2va worker; its warm captures no audio trace, the first served clip does (about 2 s);
   `_h3_guard_audio_trace` (sulphur `worker.py:3262`) may drop the trace when programs or memory moved.
   So my voice processes leave `trace_audio` True (as served).
3. Task 1950: task 1942's driver gave serving's 2048-row ladder only to the voice process; plain ran on the tree's
   ladder (padded 38912 / 82688 against 36864 / 79872). Fixed here: `_serve_ladder` for every process.

## Kit
`tt-project/t1949/` holds task 1942's kit copied verbatim (drive1942.py, run1942.sh, time1942.py, snd1942t.py,
rows1942.py, chain1942.sh, rowsnote1942.sh, unset.inc, env1942.yaml, blx04-submit.sh). To adapt: names to 1949,
scene `/home/smarton/fasth3/private/voice-ref/set-woman` (first.jpg, last.jpg, prompt.txt), references in the order
[voice, first, last], arms p1 / v1 / v18, ladder in every process, trace_audio as served, rows packed/padded per
clip, one-pass stage split in time1949.py. Tree `/home/smarton/fasth3/data/t1942/tree` (c43101b15110), build
`/home/smarton/fasth3/data/builds/91b739f8f40b`, DiT cache `/home/smarton/fasth3/data/t1942/dit_cache`, voice
`/home/smarton/fasth3/data/t1942/in/voiceB-ref.wav`; outputs under `/home/smarton/fasth3/data/t1949`.

Speaker measure: yyz2-c31u02 `/mnt/raid/smarton/fasth3-t1735`, label `clips/e1949a/wav/`, runner as
`work/run1946m.sh` (measure1735.py + extra1946.py), pass line sB >= 0.30 with sA near 0.

## Serving's ladder (for the FIRST note)
`h3_dense_ladder(pipeline)`, sulphur `ltx_server/worker.py:1210` (H3_BUCKET_STEP = 2048, H3_DENSE_TOP = 131072, lines
1206-1207), called for every H3 pipeline serving builds: a rung every 2048 rows. Sulphur's note c19fec4ede5b3c24
confirms; expect plain 77824, voice 79872 on the full forward: real for users, report as part of the voice's cost.
Coordinator 01:04 PST: each arm's sound-trace state as serving runs it, said per arm in the rows.

## Next step
1. Write the one-pass time1949.py and adapt rowsnote1949.sh; stage both in data/t1949/job/.
2. When `tm1.state` has a job id: `ttp obligation progress o966 "<job id>"`.
3. While the job waits: step 3 code read (ref2va denoise set-up, kept audio decode traces for this form),
   step 2 test ids.
4. Job done (`tm1.done`): table, speaker + sound rows (yyz2-c31u02, label e1949a), ROWS note, note to sulphur,
   `ttp obligation receipt o966`, hand-off. If the session ends first: hand off `waiting`, retry_when
   `ttp detach --check .../state/runs/7808/t1949-chain.rc`, wake_tier standard (the wake reads rows).
