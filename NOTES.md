# Task 1949: voice encoder's time split on the served one-pass voice form

State at 02:09 PST 2026-12-16 (run 7830, 5th compaction; no code change, no landing; branch holds notes and kit only).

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
Reconcile lines 1-4 of 01:52 PST: answered and posted (text: `tt-project/t1949/rows-reconcile-note.txt`).

## Coordinator 01:57 PST (newest, acked): what is left for the hand-off (o966)
(a) The repeat on yyz2-c21u08: BROKER_BOX_QUIET=1, 6 timed clips an arm, plain + both voice arms in one job or a job
    pair, a warm-up job first, each job at most 600 s (never 1200), only through tt-buddy's broker (send.sh). Rows
    told as likely by 03:15 PST, at the latest 05:27 PST; a new-time note before 03:15 PST if later.
(b) The stall (2.4 s before the first forward of split-on s44), from logs only, no extra job. READ: not found.
    Host fields of the rows: split-on s42 load1 25.9 -> 29.7, AICLK after [1225,1343]; s43 29.7 -> 31.7, 1350 before
    and after; s44 (stalled) 32.1 -> 33.5, after [1218,1337]; split-off s42 24.6 -> 24.9 (after [1300,1350]), s43
    24.9 -> 25.5, s44 25.5 -> 27.3 (after [1218,1337]); memory available 421-428 GB. The chip clock at 1218-1337
    after a clip is also there after clips with no stall (split-off s44, split-on s42): it is the clock coming down
    at the row read. `ttp machines activity blx04`: eight sulphur jobs ended rc 137 at 01:33-01:36 PST, one rc 3 at
    01:35, new drivers at 01:34, 01:37, 01:39 PST; ltx-host's broker job 006 was sent 01:34:33 PST and waited behind
    mine (chips not shared). The pipeline log has no line between 'packed sequence 78574 -> bucket 79872' at
    01:34:18.36 PST and the first forward; program cache misses 0; the voice encode (0.36 s) had ended before it.
    So: host-side set-up after the voice encode, not in what the split changes, while host load rose and serving
    restarted. A served clip could see such a stall with split on or off on a disturbed host; about 38 steady voice
    clips of jobs 962 and 970 show none. The c21u08 repeat (12 split-on clips) shows whether it follows split on.
(c) If split on holds under 0.5 s on the repeat with bytes identical: what default-on for voice jobs takes. Facts:
    key `MINIMAX_H3_AUDIO_T_SHARD` (load-time); tree default on since ltx-rt 6e3ab229be9b (Blackhole 4x8 preset,
    Flash off); serving pins 0 at sulphur `ltx_server/config.py:2464`; serving's H3 tree 54bc1bd94258 is NOT a
    descendant of 6e3ab229be9b (`git merge-base --is-ancestor` rc 1; check its preset with `git show
    54bc1bd94258:models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py | grep -n audio_t_shard`), so on serving's
    side the change is the pin 0 -> 1 (or its removal on a tree at or past 6e3ab229be9b), and it sets the key to 1
    only on a tree at or past 5b8e5dee0004; on 54bc1bd94258 leave it unset or 0 (that tree lacks hang fix
    5b8e5dee0004 of task 1891; task 1956's note b725db21c1962afd); CPU tests
    `test_pipeline_minimax_h3.py::test_resolve_audio_t_shard`, `::test_requested_audio_t_factor_precedence`.
    Against: load-time key (one loaded model cannot be on for one-pass cells and off for split cells; split cells
    wait for task 1947), the one stalled clip, voice-follow 0.164 on 1 of 3 clips (same bytes on and off), split-on
    warm cost at load (33.2 s against 45.4 s load measured: no extra).
(d) Reconcile and gap lines stay as written.

## c21u08 kit (design; state below under Next step)
`tt-project/t1949/c21/job1949c.sh <label> <run|warm|check> <procs joined by +> [<plan letters joined by +>]`,
`stage1949c.sh`, `chain1949c.sh` (from `tt-project/t1946/c21/`). Q=/mnt/raid/smarton/fasth3-c21u08/t1949 (mine),
S=.../t1946 read only (inputs `$S/in/scene-vd`, `$S/in/voiceB-ref.wav`, env `$S/env/c21.env` minus its AUDIO_T_SHARD
line, kernel cache `$S/cache/jit-91b739f8f40b` shared and written to: never two jobs at once), tree
`tree-c43101b15110`, build `build-91b739f8f40b`, models `models-t1946/minimax-h3`, DiT cache `cache/dit`.
Processes: plain (p1, shard 0, no b), voice8 (v18, shard 1), voice (v1, shard 0). Prompt `prompt-long.txt`, rung
79872. Run mode: a process starts with >= 150 s left, deadline = now + left / processes left. Warm mode: plan `w`,
a process starts only with >= 330 s left, marker `$Q/warm-<proc>.ok`. Jobs: warm (not quiet, up to 3 sends), then
QUIET job A = plain + voice8, job B = voice + voice8, plan `w+w+a+a+a+a+a+a+b`. Driver: SEED0 b -> 52, r -> 56.
c21u08 at 02:05 PST: /mnt/raid 170 G free, load1 24.0, FastH3 task 1951's job 236 running, queue empty.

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
1. Write the c21 kit, `bash -n`, `ttp killscan`, stage (df >= 150 G first), ledger entry for yyz2-c21u08, check mode,
   launch `ttp detach t1949-c21 --idle-ok "waits on the yyz2-c21u08 broker" --step none -- bash chain1949c.sh ...`.
2. FIRST-style note with box, jobs and when rows are due; the stall read (b) and (c) in a note.
3. After the jobs: tables (time1949.py), QUIET rows, ROWS note (box, load1, chip clock), byte identity, speaker
   measure, note to sulphur, `ttp obligation receipt o966` and `o973`, hand-off (`no_push`).

## State at 02:14 PST (after compaction 6)
- Written: `tt-project/t1949/c21/job1949c.sh` (bash -n ok), `drive1949.py` SEED0 b → 52, r → 56 (six a clips take 42-47).
- Still to write: `c21/stage1949c.sh` (model: t1946/c21/stage.sh; c21.env without the split key line, job.env), `c21/chain1949c.sh`
  (copy of t1946/c21/chain1946c.sh; task 1949; D=/home/smarton/fasth3/data/t1949/c21; BROKER_BOX_QUIET=1 for tag prefixes starting with q).
- Then: killscan, stage, ledger entry, check mode, `ttp detach t1949-c21 --idle-ok ... --step none -- bash chain1949c.sh r1 warm:… qa:… qb:…`.
- New fact for item (c): serving's tree 54bc1bd94258 already has the preset default `"audio_t_shard": True` (pipeline_minimax_h3.py:603,
  read at 997-999); not a descendant of 6e3ab229be9b but the same default. [WRONG, corrected twice below: that default
  sits in the 4x32 preset, and 54bc1bd94258 lacks hang fix 5b8e5dee0004. The key at
  /home/smarton/sulphur/ltx-server/ltx_server/config.py:2464 goes to 1 only on a tree at or past 5b8e5dee0004; on
  54bc1bd94258 leave it unset or 0. The split comes to serving with its tree move.] CPU tests: test_resolve_audio_t_shard,
  test_requested_audio_t_factor_precedence in models/tt_dit/tests/models/minimax_h3/test_pipeline_minimax_h3.py.

## State at 02:21 PST (after compaction 7)

- Chain `t1949-c21` (detached 02:15:47 PST, pid 2547318): steps warm -> qa -> qb, 8 forwards, on yyz2-c21u08 through tt-buddy's broker.
  Log `/home/smarton/fasth3/tt-metal/tt-project/state/runs/7830/t1949-c21.log`, rc `.../t1949-c21.rc`; chain data `/home/smarton/fasth3/data/t1949/c21/{broker,log}`.
  First send `r1-warm1` = broker job 242 (running 02:16 PST). Ledger entry #10945 for `/mnt/raid/smarton/fasth3-c21u08/t1949`.
- `tt-project/t1949/c21/fetch1949c.sh [r1]`: brings out/ and jobs/ back, quiet rows, runs time1949.py on qa, qb and the combined folder.
- 02:17 PST update (order 6525, obligation o983), acked 02:19 PST: the served recipe (ErosMax, 10 s first + last, one pass of 4 forwards)
  plain twin / voice split off / voice split on goes into the quiet repeat, first if box time is short; each arm padded as serving pads it
  (plain on its own rung); token-length part sized at 4 and 8 forwards: (i) extra voice rows on the same rung (+10-11 ms a forward, job 000),
  (ii) the forced ladder step (+23 ms a forward, job 007), (iii) the encode, (iv) the rest; then the cuts with seconds and what each needs.
  Rows promised in chat likely 03:32 PST, latest 05:37 PST; a new-time note before 03:30 PST if later.
- Next step: read serving's request keys for the 4-forward recipe (read only; not found -> note to sulphur + note here), add a forwards
  switch to drive1949.py and job1949c.sh (own warm markers `warm4-<proc>.ok`, own out folders), re-stage between jobs, new chain
  warm4 -> q4a -> q4b, then the 8-forward pair. Skip of the 8-forward steps of the running chain without a kill:
  `touch /home/smarton/fasth3/data/t1949/c21/step-qa.done step-qb.done`.

## State at 02:31 PST (after compaction 8): handed off `waiting` on chain t1949-c21b

Order 6525 (served 4-forward recipe) is set up and queued. What changed for it:
- `drive1949.py`: `T1949_FORWARDS` (4 or 8, default 8). 4 = serving's "high" recipe: 5 steps, `MINIMAX_H3_PROMPT_KEYFRAMES=1`;
  the plain arms (kind "image") also get `MINIMAX_H3_LOWRES_STEPS=0`, the voice arms (kind "ref2v") do not. Read from
  `/home/smarton/sulphur/ltx-server/ltx_server/h3.py` (read only): `STREAM_FORWARDS = 4` (452), `job_steps` (568),
  `LOWRES_OFF_CELLS` (367), `request_env` (921), kind (3376); load env `H3_SOL_ATTN=0` (240). No LCM, no dense-job key.
  In the tree `MINIMAX_H3_LOWRES_STEPS=0` equals unset for v1t at 10 s (read from pipeline lines 3030-3040, 3222-3228; not measured).
- `c21/job1949c.sh`: arg 5 = forwards (4 or 8). At 4: warm markers `warm4-<proc>.ok`, plain runs arms `p1,p1s` (the short-prompt
  twin one rung lower: one ladder step at 4 forwards, quiet), `PER=200`.
- `c21/after1949c.sh`: starts `chain1949c.sh` once another chain's rc file exists. `c21/fetch1949c.sh`: pairs qa/qb (comb),
  q4a/q4b (comb4), q8a/q8b (comb8); tables in `/home/smarton/fasth3/data/t1949/c21/rows/<step or comb>/time.md`.
- Staged on the box at 02:27 PST (`STAGE_DONE free 165 G`). Markers `step-qa.done`, `step-qb.done` touched by hand so the first
  chain (t1949-c21, 8-forward warm-up) ends after its warm step: those two steps did NOT run.

Running: `t1949-c21` (pid 2547318; warm sends, 8 forwards; warm1 rc 7 at 02:22:34 PST, `warm-plain.ok` there). Then
`t1949-c21b` (detached 02:28 PST; rc `tt-project/state/runs/7830/t1949-c21b.rc`, log `.../t1949-c21b.log`) with steps
fw (4-forward warm-up, up to 4 sends) -> q4a (plain + voice8) -> q4b (voice + voice8) -> ew (8-forward warm-up, skips what
is warm) -> q8a -> q8b. Tags `r1-<step><n>`; out folders `/mnt/raid/smarton/fasth3-c21u08/t1949/out/<tag>/`.
Told in chat (note 02:29 PST): 4-forward rows likely by 03:45 PST, 8-forward by 04:15 PST, at the latest 05:37 PST.

Exact next step (the wake, standard tier):
1. `tail -n 30 tt-project/state/runs/7830/t1949-c21b.log`; `bash tt-project/t1949/c21/fetch1949c.sh r1` (no device).
2. Per job: ROWS note with the box, load1, chip clock, QUIET row ('clean: yes' or both loads), packed/padded rows per arm,
   stage table (`rows/q4a`, `rows/q4b`, `rows/comb4`; then the q8 ones), byte identity split on against off (hashes in rows.jsonl),
   the repeated-voice clip (plan b), whether the stall follows split on (12 split-on clips per pair).
3. Speaker measure of the new voice clips through the yyz2-c31u02 runner (`/mnt/raid/smarton/fasth3-t1735/work/run1949m.sh`).
4. Token-length part at 4 and at 8 forwards: (i) extra voice rows on the same rung = (v1 - p1) one forward x forwards;
   (ii) one ladder step = (p1 - p1s) one forward x forwards; (iii) encode = vae_encode difference; (iv) the rest. Cuts: a finer
   ladder step for voice clips (traces to warm, a serving change); fewer voice rows / a shorter padded voice (a tree change).
   blx04 so far (not quiet, 8 forwards): (i) +0.010-0.011 s a forward = +0.08-0.09 s; (ii) +0.023 s a forward = +0.18 s, and 0
   with the long served prompt (plain 78027 and voice 78574 both pad to 79872); (iii) +0.73 s split off, +0.17 s split on;
   (iv) set-up +0.12, text encode +0.02, other +0.04.
5. `ttp note --to sulphur` (default-on = drop the pin at `ltx_server/config.py:2464` and reload [corrected below: only on a tree at or past 5b8e5dee0004; on 54bc1bd94258 leave it unset or 0]; rows; open condition from the
   spec), receipts for o966, o973, o983, `bin/fasth3-box-hours add` if send.sh did not book the jobs, result.json.
If q8a/q8b still run at the wake: deliver the 4-forward rows first, then hand off `waiting` on the rc file again.

## State at 03:31 PST (run 7848, after compaction 1 of this run)

Done and read (yyz2-c21u08, tt-buddy's broker, quiet option, tree c43101b15110, sound trace on, serving's ladder, 6 timed clips an arm, AICLK 1350, cache misses 0):
- 4 forwards (served recipe, order 6525), jobs r1-q4a1 + r1-q4b1: plain p1 9.55 s, plain short prompt p1s 9.46 s, voice split off v1 10.52 s (+0.97), voice split on v18 9.96 s (+0.41 = encode +0.17, set-up +0.12, forwards +0.08, text +0.02, other +0.02). v18 - v1 = -0.57 (encode -0.56). Repeated voice: v1 9.84, v18 9.81-9.85. Hashes on against off: pictures 9 of 9, sound 8 of 8. QUIET rows `clean: no` for both (load1 7.95 > 7.52, 10 of 19 clean; 7.59 > 9.61, 6 of 14 clean). ROWS note sent.
- 8 forwards, job r1-q8a1 (QUIET `clean: yes`, 13 of 13, load1 7.16 > 4.93, window 03:20:14-03:27:21 PST): p1 17.26 s, v18 17.64 s (+0.38 = encode +0.17, set-up +0.12, forwards +0.08, text +0.01); repeated voice v18 17.51.
- Per step (rows.jsonl step_end_s): steady forward p1 1.902 (4 fw job) / 1.910 (8 fw job), p1s 1.878, v1 = v18 1.920. First step end p1 1.99-2.00, voice 2.13 (set-up +0.13).
- Tables: `/home/smarton/fasth3/data/t1949/c21/rows/{q4a,q4b,comb4,q8a}/time.md` (at head 4e0ffc5d824f time1949.py's header said "blx04, one pass 8 forwards" on every table: wrong box on all of them and wrong forward count on the q4 jobs. The rows are from yyz2-c21u08; q4 jobs 4 forwards, q8 jobs 8 forwards. Fixed in 2aa0598cb038: the header comes from the rows, and the tables are regenerated).
- Speaker measure of the 4-forward clips started on yyz2-c31u02: label `e1949b` (`clips/e1949b/wav/`, runner `work/run1949n.sh <label>`, output `work/measures-e1949b.jsonl`, `work/extra-e1949b.jsonl`, done marker `work/measures-e1949b.done`). First rows: v18-s42 sB 0.370 sA 0.031, v18-s43 sB 0.278 sA 0.046.

Open in this run: job r1-q8b1 (chain t1949-c21b, rc `tt-project/state/runs/7830/t1949-c21b.rc`), speaker rows, note to sulphur, receipts o966 / o973 / o983, box hours, result.json.

## State at 03:46 PST (2026-12-16), run 7848: all rows in, sizing of the cuts, hand-off next

Done (no device job queued or running, nothing detached):
- 4-forward rows (jobs r1-q4a1, r1-q4b1) and 8-forward rows (r1-q8a1, r1-q8b1) on yyz2-c21u08, tree c43101b15110,
  tables in /home/smarton/fasth3/data/t1949/c21/rows/{q4a,q4b,comb4,q8a,q8b,comb8f}/time.md.
  New voice over the plain twin (6 timed clips an arm): 4 forwards split off +0.97 s, split on +0.41 s;
  8 forwards split off +0.96 s, split on +0.38-0.39 s. Repeated voice +0.24 to +0.30 s. Split on against off:
  pictures 9 of 9 and sound 8 of 8 byte-identical at both step counts.
- Speaker rows: 4 forwards mean 0.39 (4 of 6 at 0.30 or more), 8 forwards mean 0.35 (4 of 6); wrong voice 0.005-0.096.
- Notes to sulphur: 0a4724f1d2cff1f9 (03:39 PST; it crossed with the coordinator's hand-over 757d296f4cf9db75) and
  the one correcting note 10f62d82830b7941 (on tree 54bc1bd94258 removing the pin leaves the split off). Its advice
  to set the key to 1 there was wrong and is withdrawn by task 1956's note b725db21c1962afd: the key goes to 1 only on
  a tree at or past 5b8e5dee0004; on 54bc1bd94258 leave it unset or 0.
- Coordinator update of 03:40 PST acked: no second hand-over; owed: the sizing of the cuts from records and code.

Sizing of the cuts (estimates from records and code, no device job):
- set-up +0.12-0.13 s: base H3 pipeline has no short condition buffer; Flash has (`condition_video_short_rows = 8192`,
  pipeline_minimax_h3_flash.py:283, commit dc803793a692: set-up 0.19-0.20 -> 0.09-0.10 s, clips byte-equal 9 of 9).
  Setting it on the base pipeline: about -0.10 s a clip, small change (one attribute + CPU tests), one device job.
- ladder step +0.09 s at 4 forwards (only against a plain twin one rung lower): a rung just above the voice form
  (78574 packed; 78848, or 78592 at the 256 alignment of the 4x8 mesh) drops about 1024 padded rows at about
  11 us a row a forward: about -0.04 to -0.05 s at 4 forwards. Serving's ladder setting plus its warm traces.
- voice's 547 rows +0.04-0.07 s at 4 forwards: 2 rows per 25 ms of voice (references.py, hop 800, stereo), so only a
  shorter voice cuts them (half the voice: about -0.02 to -0.035 s); recipe change at serving, needs a voice-follow check.
- voice encode +0.17 s: +0.06 s also for a seen voice (per-request resample and hash, reference path for the two
  pictures), +0.11 s the encoder's device run at the fixed 604 hops. The worker's cache removes the 0.11 s for a seen
  voice (measured). A shorter fixed encoder length (402 hops for a 10 s clip): at most about -0.04 s, not small.

Next step: `ttp note` with the sizing, obligation receipts o983, o966, o973, `tp-commit --check`, result.json
(status done, no_push, message for chat c3897f6, follow-up code task for the set-up cut).

Correction of the "New fact for item (c)" line above (checked again 03:50 PST): on serving's tree 54bc1bd94258 the
`"audio_t_shard": True` of pipeline_minimax_h3.py:603 sits in the (4, 32) preset (lines 585-606); the (4, 8) preset
(lines 564-578) has none. So on 54bc1bd94258 dropping the pin leaves the split off. Dropping the pin is enough only
on a tree at or past 6e3ab229be9b (c43101b15110 is). Sent to sulphur as note 10f62d82830b7941, which also said to set
the key to 1 on 54bc1bd94258: wrong, that tree lacks hang fix 5b8e5dee0004 (task 1891). Second correction (04:08 PST,
task 1956's note b725db21c1962afd, acked by sulphur with note 3e6fd8121e8793b6): set the key to 1 only on a tree at
or past 5b8e5dee0004; on 54bc1bd94258 leave it unset or 0. The split comes to serving with its tree move to
c43101b15110.
Receipts recorded 03:48 PST for o983, o966, o973. Sizing note posted 03:47 PST. Left: result.json.

## Fix round after review round 1 (run 7859), state at 04:22 PST 12-16: paused until 04:58 PST

Paused by the coordinator's update of 04:21 PST (limit of 4 workers); go on from here at 04:58 PST. CPU only: no
device job, no note to sulphur, nothing pushed to ltx-rt (`no_push`).

Done so far:
- The old tables are kept in `/home/smarton/fasth3/data/t1949/c21/rows-4e0ffc5d/` (as of head 4e0ffc5d824f: they
  hold the guard-signal column, `same` on every timed clip, sound decode 0.06 s traced in every arm).
- The logs of jobs r1-q8a1 and r1-q8b1 are local (`c21/jobs/`); `c21/out/` is complete (rsync dry run: nothing to copy).
- `c21/quiet-rows.log` holds the QUIET rows of all four jobs, read from the lane's `quiet/rows.log` on yyz2-c21u08
  at 04:13 PST: q4a1 clean no (10 of 19 clips), q4b1 clean no (6 of 14), q8a1 clean yes (13 of 13), q8b1 clean no
  (5 of 14).
- `tt-project/t1949/time1949.py` is edited and compiles, not yet run: box from the load rows, forward count from
  the timed clips' step ends, ladder checked from the load rows, optional 3rd argument = the quiet rows log (QUIET
  line per job in the table and the note), guard-signal column gone.

Next, in this order:
1. Regenerate the six tables: `python3 tt-project/t1949/time1949.py <folder> $D/rows/<name> $D/quiet-rows.log` with
   D=/home/smarton/fasth3/data/t1949/c21 for out/r1-q4a1 > q4a, out/r1-q4b1 > q4b, comb4 > comb4, out/r1-q8a1 > q8a,
   out/r1-q8b1 > q8b, comb8f > comb8f; diff each against `rows-4e0ffc5d/` (seconds unchanged; headers, QUIET lines
   and the dropped column differ).
2. `drive1949.py`: delete the second clip loop (lines 384-421), SEEDS, the `r` letter, the decode-watch reads and
   the `ttnn` import; the input shift counts across arms (`n = k * len(PLAN) + i`); PLAN required.
3. `run1949.sh`: line 48's done-json skip, the `[ -n "$KILL" ]` check, MP_PLAIN/MP_VOICE to one, T1949_SEEDS;
   `chain1949.sh`: history comments and first_note's late note; `c21/job1949c.sh`: T1949_SEEDS and the `r` letter;
   `c21/fetch1949c.sh`: pairs q4a/q4b/comb4 and q8a/q8b/comb8f, the quiet log as 3rd argument; delete
   `wait1949.sh` and `c21/after1949c.sh`.
4. Notes: the wrong header line (the "wrong table label" line above), and every line that tells serving to set
   MINIMAX_H3_AUDIO_T_SHARD=1 on the served tree must read: only on a tree at or past 5b8e5dee0004; on 54bc1bd94258
   leave it unset or 0 (coordinator update 04:13 PST; task 1956's note b725db21c1962afd is the correction sulphur has).
5. py_compile, bash -n, `ttp killscan` on the changed scripts, the kit copies in /home/smarton/fasth3/data/t1949/job/,
   commit, the lean lane on `git diff 4e0ffc5d824f..HEAD`, `ttp checks --target origin/ltx-rt`, hand-off.

## Fix round, run 7884, state at 05:36 PST 12-16: fix round done, checks on the final head and result.json left

CPU only in this run: no device job, no note to sulphur, nothing pushed (`no_push`).

Done:
1. Tables regenerated from the saved rows with the fixed time1949.py (2aa0598cb038): q4a, q4b, comb4, q8a, q8b,
   comb8f under `/home/smarton/fasth3/data/t1949/c21/rows/`. Headers now name yyz2-c21u08 and 4 or 8 forwards, each
   carries its jobs' QUIET rows; `recs.jsonl` equal to the old ones (`rows-4e0ffc5d/`), no second changed.
2. `drive1949.py`: second clip loop, SEEDS, the `r` letter, the decode-watch device reads and the `ttnn` import are
   gone; PLAN is required; the input shift counts across arms (`n = k * len(PLAN) + i`), so a second arm of one
   process never gets inputs the first already encoded. Read of the saved rows for that concern: in job r1-q4a1 the
   short-prompt arm's picture/voice encode is 0.173-0.184 s a timed clip against 0.188-0.201 s for p1; a hit on the
   kept encode reads 0.005 s. So no row of the 4-forward tables holds a cache hit, and the "p1 minus p1s" row stands
   (wall +0.09 s, forwards +0.09 s).
3. `run1949.sh` (5th argument required: `check` or `plan=<letters>`, else exit 2; one model path; no done-json skip),
   `chain1949.sh` (history comments, late note), `c21/job1949c.sh`, `c21/fetch1949c.sh` (pairs q4a/q4b/comb4 and
   q8a/q8b/comb8f, quiet log as 3rd argument); `wait1949.sh` and `c21/after1949c.sh` deleted. py_compile, `bash -n`,
   `ttp killscan` clean; `run1949.sh 570 chk p1 - check` collects 1 test, rc 0. Kit copies in
   `/home/smarton/fasth3/data/t1949/job/` equal the worktree's.
4. Notes: the wrong-header line and every line on the key corrected (rule: the key goes to 1 only on a tree at or
   past 5b8e5dee0004; on 54bc1bd94258 leave it unset or 0).

5. Lean lane (fresh opus reviewer, skill tt-ponytail-review) on `git diff 4e0ffc5d824f..HEAD`:
   - at f5c49933ef50: fail, 1 block (chain1949.sh still sent run1949.sh a `-` as 5th argument: a blx04 job that
     would exit 2 at once) and 3 notes (stale stop / done files, a job with no QUIET row dropped silently, an empty
     plan letter). All four fixed in 88ffa08d6e0a: the chain refuses a step without `check` or `plan=<letters>` before
     it sends any job.
   - at 88ffa08d6e0a: pass, 0 blocks, 2 notes (no QUIET row and load over 8 lost the not-quiet mark; `plan=` with no
     letters accepted). Both fixed in the commit after it, and fetch1949c.sh keeps the saved quiet rows when a read
     comes back empty.
   The six tables regenerated with the final time1949.py are byte-equal to the ones on disk.
6. `ttp checks --target origin/ltx-rt` at 88ffa08d6e0a: 4 checks passed (run 7884 `checks.log`); run again on the
   final head.
7. Kit on yyz2-c21u08 removed at 05:35 PST with the ledger's undo command (`/mnt/raid/smarton/fasth3-c21u08/t1949`,
   0.5 G; /mnt/raid 216 G free), ledger entry 10945 closed. Before it: all five t1949 jobs there `completed`, none
   running or queued; rsync dry run of out/ and jobs/: 0 files to copy. `c21/fetch1949c.sh` and `c21/job1949c.sh` now
   need `c21/stage1949c.sh` again before they can run; the local data under /home/smarton/fasth3/data/t1949/c21 is complete.
8. Obligations o966, o973, o983, o996: all `received` (o996 by task 1956's note b725db21c1962afd). Nothing sent to sulphur.

Left: result.json (status done, `no_push`), with the chat message for c3897f6.
Times: the commit messages of f5c49933ef50 ("state at 05:40 PST") and be55993b815c ("state at 06:12 PST") name
wrong times; the commits were made at 05:24 PST and 05:35 PST.
`ttp checks --target origin/ltx-rt` at be55993b815c: 4 of 4 passed (05:38 PST).
Side effect to report: at 05:38 PST I ran `ttp web` to get a link base for the chat message; it found the web app
not answering on localhost:18701 and restarted the daemon by itself ("Tried: restarted the daemon (restarted)").
`ttp status` right after: daemon running, 6 tasks running (this one among them); no worker was stopped that I can see.
