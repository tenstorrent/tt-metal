# Task 1949: voice encoder's time split on the served one-pass voice form

State at 01:56 PST 2026-12-16 (run 7830, 3rd compaction; no code change, no landing; branch holds notes and kit only).

## Results so far (blx04 jobs 000 = time1 and 007 = short1; sound trace on in every arm, serving's ladder)
Tables: `/home/smarton/fasth3/data/t1949/rows-time1/time.md`, `rows-short1/time.md`. Loads: plain 32.9 s, voice split
on 33.2 s, voice split off 45.4 s. Rows packed/padded: plain 78027/79872, voice 78574/79872. load1 24.6-32.1 (job
000), 24.7-40.0 (job 007), AICLK 1350, box not quiet.
```
arm | wall | text enc | pic/voice enc | set-up | forwards | denoise other | pic decode | sound decode | other | one forward
p1  | 17.36 | 0.38 | 0.20 | 0.10 | 15.33 | 0.01 | 1.22 | 0.07 | 0.05 | 1.917
v1  | 18.37 | 0.40 | 0.93 | 0.22 | 15.42 | 0.02 | 1.22 | 0.07 | 0.08 | 1.927
v18 | 18.60 | 0.42 | 0.36 | 1.01 (0.21-2.58) | 15.42 | 0.02 | 1.24 | 0.07 | 0.06 | 1.928
```
Clip walls: p1 17.40/17.34/17.35; v1 (split off) 18.36/18.34/18.39; v18 (split on) s42 17.83, s43 17.81, s44 20.15
(a 2.4 s stall before the first forward on s44). v1 - p1 = +1.00 s; v18 - p1 = +1.23 s mean, +0.46 s on the 2 clean
clips. Split on against off: pictures 5 of 5 byte-identical, sound 4 of 4. The repeated-voice `b` clip did not run.
Short job: p1 78027/79872 wall 17.41 (forward 1.919); p1s 77511/77824 wall 17.06 (forward 1.896): +0.35 s =
picture encode +0.18, forwards +0.18.
Speaker (yyz2-c31u02 `/mnt/raid/smarton/fasth3-t1735/work/measures-e1949a.jsonl`, `extra-e1949a.jsonl`; I wrote
`work/run1949m.sh`, `clips/e1949a/wav/*.npy` there): to the sent voice v1-s42 0.346, v18-s42 0.346, v18-s43 0.164,
v18-s44 0.511; to the wrong voice 0.019-0.077; plain twins 0.062-0.112; clip share 0.0; voice rms -19.0..-20.0 dBFS.
The 0.30 line holds on 2 of 3 split-on clips; split on and off are the same bytes.
Posted: FIRST note, two model-free ROWS notes, my ROWS note of about 01:50 PST (rows a/b/c of the 01:28 addendum),
`update:` ack of order 6516, obligation progress o966 and o973 at about 01:50 PST.
NOT done: answers to the coordinator's 01:52 PST reconcile lines (below), the repeat job, note to sulphur,
obligation receipts, hand-off.

## Coordinator 01:52 PST: four lines to answer in NOTES and one more ROWS note (logs of jobs 000 and 007 first)
1. ab-check split on against off: mine on slower by 0.23 s, task 1942 (jobs 962, 970) on faster by 0.49 / 0.62 s.
   Per-clip seconds, on minus off per stage, which holds. If the logs cannot tell: one job (both arms + plain) to
   yyz2-c21u08 with BROKER_BOX_QUIET=1, a warm-up job first, at most 600 s each.
2. What 'set-up' holds and what differs voice against plain; beside task 1942's 'a new voice on one pass: 0.86 s
   encode, 18.75 s against 17.55 s'; the cut that removes it and what it needs.
3. reconcile: split off minus plain (+1.00 s) by stage; short job: which stage holds the 0.17 s beside the forwards.
4. gap: 0.5 s line; each open cut with seconds a clip; the gap left.
Order 6516: jobs go to yyz2-c21u08 first (send.sh, quiet, warm-up job first), blx04 only while c21u08's broker has
a job running or waiting. Nothing written on yyz2-c21u08 yet. Design of the c21u08 kit: `tt-project/t1949/c21/`
(job1949c.sh from `tt-project/t1946/c21/job1946c.sh`, stage and chain likewise; Q=/mnt/raid/smarton/fasth3-c21u08/t1949,
1946's staging read only, own env file without the AUDIO_T_SHARD line, inputs `$T/t1946/in/scene-vd` + voiceB-ref.wav,
kernel cache `$T/t1946/cache/jit-91b739f8f40b` never by two jobs at once, warm-up job then the QUIET job).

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
1. Answer the four lines above from `out/time1-j000/*/run-*.log`, `rows.jsonl` and time1949.py's stage bounds; post
   one ROWS note; write them here.
2. The repeat (p1 + v18, 5-6 timed clips, one repeated-voice clip): yyz2-c21u08 first, blx04 only while that broker
   is busy. Then ROWS note with box, load1, AICLK and the QUIET row.
3. Note to sulphur; `ttp obligation receipt o966` and `o973`; hand-off (`no_push`).
