# Task 1949: voice encoder's time split on the served one-pass voice form

State at 01:06 PST 2026-12-16 (run 7808, 4 compactions). No job sent yet, no code change, no landing.
Kit: files renamed to *1949*, drive1949.py patched and compiling (arms p1/v1/v18, refs [voice, first, last], scene
set-woman, serving's ladder in every process, trace_audio left as the preset has it, `_watch_decode` logs decode
seconds + serving's guard signals, seeds per plan letter). NOT yet adapted: run1949.sh (paths: the sed turned
`data/t1942` into `data/t1949`; tree, dit_cache, voice must point back to data/t1942), time1949.py (still the split
form's logic), chain1949.sh (CHAIN_TASK, reason, 1946/1947 gate, FIRST note), blx04-submit.sh reason, rowsnote, spec.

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
1. (done) Read serving's ladder for these jobs from sulphur's files (read only).
2. Adapt the kit, stage to `/home/smarton/fasth3/data/t1949/job/`, collect-only check, killscan, device-lint.
3. `ttp detach t1949-chain --idle-ok "waits on the blx04 broker" -- bash .../chain1949.sh`; FIRST note when sent.
4. While it waits: read the ref2va set-up path and the audio decode trace keeping for step 3.
