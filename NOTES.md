# Task 1949: voice encoder's time split on the served one-pass voice form

State at 01:30 PST 2026-12-16 (run 7808 handed off `waiting` at its 8th compaction; no code change, no landing).
**blx04 broker job 000 (job time1) was sent at 01:25 PST and is queued** (log
`/var/log/tt-device-broker/2026-12-16_092538_000.log`); the chain posted the FIRST note and the o966 progress itself.
Both detached jobs of run 7808 keep running:
- `t1949-chain2` (rc `state/runs/7808/t1949-chain2.rc`): job time1 (arms p1, v18, v1; plan w,w,a,a,a,b), then job
  short1 (plain only: served-length prompt p1 against short prompt p1s). State
  `/home/smarton/fasth3/data/t1949/tm1.state`, steps `chain-steps.log`, rows
  `/home/smarton/fasth3/data/t1949/out/{time1,short1}-j<job>/{plain,voice8,voice}/rows.jsonl`.
- `t1949-rows2` (rc `state/runs/7808/t1949-rows2.rc`): tables in `/home/smarton/fasth3/data/t1949/rows-{time1,short1}/`
  (`time.md`, `note.txt`), a ROWS note per job, model-free.
Wait probe: `bash /home/smarton/fasth3/data/t1949/job/wait1949.sh` (copy in `tt-project/t1949/`): passes when job
time1 ended, the chain ended, or task 1946's yyz2-c21u08 staging file exists while job time1 has not started on blx04 (then: stop the chain with `ttp detach --stop t1949-chain2` only after the same job is sent to yyz2-c21u08, kill job 000 by its id, never both run).
Kit (commit a9998e800401): every arm runs `prompt-long.txt` (500 words) on the 79872 rung (`T1949_RUNG`, the driver
stops an arm on another rung); `p1s` = plain with the short prompt (77824); sound trace on in every arm, as served.
NOT done: speaker measure on yyz2-c31u02 (label e1949a), reading the tables, note to sulphur, step 3 cuts,
`ttp obligation receipt o966`, final hand-off.

## Order 6511 (01:22 PST): do not serialize on blx04
Send a job to whichever of blx04 and yyz2-c21u08 starts it sooner. Task 1946 stages ErosMax weights and tree
c43101b15110 on yyz2-c21u08 (paths in `/home/smarton/fasth3/data/t1946/job/c21u08-staging.txt` once it exists). On
yyz2-c21u08: only `templates/broker-box/send.sh` (tt-buddy's broker), `BROKER_BOX_QUIET=1` for a timing job, seconds
rows only with the QUIET row, AICLK read inside the job at its start, staging read only, my kit copy under
`/mnt/raid/smarton` (df of /mnt/raid at 150 G free or more before each step), all arms of an A/B in one job on one
box, the ROWS line names the box, load and chip clock. The hand-off names the paths written there.
Done for it so far: nothing written on yyz2-c21u08 (job time1 got its blx04 id at 01:25 PST, before the staging
was up). If a later job (short1, a step 3 both-arms job) would wait at blx04 while the staging is up, send it there:
the kit needs its paths (tree, build, DiT cache, weights, voice file, scene pictures and prompts) as variables first.

## Orders in force
- Spec: one blx04 broker job, arms plain (t2va, first + last), voice split off, voice split on; one pass 8 forwards
  (`num_inference_steps=9`, `MINIMAX_H3_PROMPT_KEYFRAMES=1`), plan `w,w,a,a,a,b`, seeds 42-44.
- Coordinator 00:52 PST: one FastH3 job at a time on blx04, all arms in one job. 01:11 PST: no hold behind tasks
  1946/1947; every arm on a served-length prompt (79872 rung); short-prompt plain arm as a labelled row.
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
confirms. With served prompts both forms pad to 79872 (coordinator 01:11 PST); a short prompt puts plain on 77824.
Coordinator 01:04 PST: each arm's sound-trace state as serving runs it, said per arm in the rows.

## Step 3 read from code (Explore subagent, 01:24 PST; not checked line by line by me, not measured)
P = `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py`.
- Sound decode: ref2va decodes the same latent length as t2va (reference rows dropped, P:5686-5709). Kept audio
  decode traces (`models/tt_dit/models/audio_vae/vocoder_ltx.py:464-540`, keyed by latent shape, up to 12, on by
  `hold_capture_frees = True` in `decoder_minimax_h3_audio.py:147-149`) have no ref2va exclusion: they apply to this
  form. With `trace_audio` on in both arms no voice-only decode cost is expected; job time1 says.
- Denoise set-up, every clip, ref2va only or larger: condition video padded and uploaded to 149,632 rows against
  2,112 for t2va (P:525, 5263-5268); condition audio 2,432 rows (P:5273-5281); `prepare_static_sources` over the
  61,440-row prompt plus both, then a device sync (P:5286-5306); per-step selector 12x128 against 9x128
  (P:5401-5412). AdaLN tables (12 rows a step against 9) are written once per schedule, not per voice
  (P:4403-4430). RoPE and index tensors are rebuilt only when the shape key changes (P:5235-5259, 5316-5363).
- Candidate cut for set-up: a short condition buffer for a voice plus two pictures, as Flash has
  (`pipeline_minimax_h3_flash.py:283`, 8,192 rows), and reuse of the condition-audio upload when the voice is the
  same. Size unknown until the job's set-up row is read.
- Reference encode: cache `_reference_rows` keyed by (shape, dtype, sha256), 32 entries (`references.py:235-347`);
  a new voice with the same pictures re-does only the voice encode (padded to 604 hops).
- Step 2 test ids that pin the split's resolve: `models/tt_dit/tests/models/minimax_h3/test_pipeline_minimax_h3.py::
  test_resolve_audio_t_shard` and `::test_requested_audio_t_factor_precedence` (lines 122, 126); the Flash-off and
  switch tests named in the summary (test_flash_minimax_h3.py ~312-349, test_transformer_switch_minimax_h3.py
  211-288, test_audio_minimax_h3.py:905) still need their exact ids.

## Next step
1. Probe passes with `job time1 ended`: read `/home/smarton/fasth3/data/t1949/rows-time1/time.md` (rows packed and
   padded per arm must read 79872, sound-trace state per arm, load1, AICLK, clip hashes split on against off). If the
   job ended 6, read the `failed` row of the arm's rows.jsonl and the last 20 lines of its `run-*.log` first.
2. Speaker measure on yyz2-c31u02: copy `out/time1-j000/{voice,voice8}/audio-*.npy` to
   `/mnt/raid/smarton/fasth3-t1735/clips/e1949a/wav/`, run there as `work/run1946m.sh` does (extra1946.py and
   measure1735.py with label e1949a, detached, `.done` marker); pass line sB >= 0.30 with sA near 0. Post a ROWS
   note with the speaker rows and the sound's own rows.
3. `rows-short1/time.md` when job short1 ended (the labelled short-prompt row).
4. Note to sulphur (the split is on by default in the tree since 6e3ab229be9b, load-time key, its pin to 0 can go
   for one-pass voice loads on a tree at or past it, split cells stay off only by its pin, warm cost at load, the
   rows); `ttp obligation receipt o966`.
5. Step 3: size the set-up cut from the set-up row; a fix is its own commit with a both-arms job, or a
   `continue:` follow-up. Then the hand-off (`no_push`: the branch holds notes and drivers only).
