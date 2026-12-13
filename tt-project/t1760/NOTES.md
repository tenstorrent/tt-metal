# Task 1760: the card's ErosMax reference file after the hand-over (continues task 1756)

Run 6962, started 06:17 PST 2026-12-13. Folder on the box: task 1756's own, /mnt/raid/smarton/fasth3-d30u08/t1756
(ledger entry 9915), with new inputs `in-pier`, the process lists `procs/` and new labels under `out/`.

## Rule lines (written 06:25 PST 2026-12-13, before any clip of this task)

Task 1756's lines V, W, P-A, P-B1, P-B2, P-B3, P-C, P-D, P-E, S and Q hold unchanged (tt-project/t1756/NOTES.md).
Added for part A, dated 06:25 PST 2026-12-13:

- (P-B1m) beside the luma offset at frame 120: the mean over frames 100-140 of the luma offset from the start
  picture on the still pixels (the same mask and trim as `picture_offsets`), the card's file against v1t of the same
  seed and arm. The darkening "repeats" on a seed when the card's frame-120 offset is more than 2.0 grey levels under
  v1t's (line P-B1 as written) on at least one of that seed's clips; it is "a band, not one frame" when the 100-140
  mean is also more than 2.0 under. The whole-frame mean luma (no mask) at 120 and over 100-140 is given beside it.
- Part A's verdict word: "repeats" = 2 of 3 seeds or more with a frame-120 miss on the second picture.
- Windows of line P-A on the second picture (fixed before the clips, the man's picture's own): wl = 16,40,192,192
  (sky, upper left) and wr = 1120,470,192,192 (sea, right).

## Second picture (part A): the fisherman on the pier

- Source: the project's own generated clip tt-project/baselines/t19/conv_gen2.mp4 (sha256 b2db587eb3ee, 1920x1088,
  24 fps, 145 frames), the sibling of the man's source clip conv_gen0.mp4. No real person, no user data.
- first.jpg = frame 24 (1.0 s), last.jpg = frame 132 (5.5 s), the same times as the man's set, scaled to 768 high
  and centre-cropped to 1344x768 with ffmpeg lanczos. Set: /home/smarton/fasth3/private/voice-ref/set-pier.
- Why: of the pictures the project holds it is the one other clip with a person and clear camera motion (a push-in
  toward the man with the horizon and the pier moving through the frame), and the person is a man, so voice A (male,
  LibriSpeech speaker 61) fits. Weak points, said up front: the man is small and back-lit at the start and his mouth
  is hard to see, so the model may speak less clearly; the words line W tells.
- Prompt: the set's form with the same spoken line (prompt.txt there).
- Plan a file: wanc-s42, anc-s42/43/44 (no sound reference), va-s42/43/44 (voice A). 12 timed clips in all.

## Jobs
(see the log below)

## Update of 06:27 PST 12-13 (coordinator, message 5280) and what is done

- Step 1 done 06:31 PST: two replies on the serving project's note d50da307ffd32fd2: dfe78e5381040035 (where the
  file is, what comes when) and e3fca07b869b69ee (the owner's agent's three conditions, verbatim). Texts: tmp/reply-a.txt, tmp/reply-b.txt.
- Step 2 (added read): luma fit against the start picture on still pixels at frames 0, 8, 24, 120 by the method of
  /home/smarton/chat-run/dark.py (read only), copied into read1760.py mode `luma` with PyAV (no ffmpeg on the box):
  5x5 means, still = |f24 - f8| < 3 and |f120 - f24| < 6, x = the picture's luma in the clip's range
  (TV: 16 + 0.859 x picture, BT.601, cover-cropped), fit Y[frame] = gain * x + offset; the mean offset on the still
  pixels; the line's value at 30 (shadows) and 220 (highlights); whole-frame mean luma against the picture; the
  rule's two windows. First on task 1756's clips (woman, man), then pier. Note `ROWS card luma:` + the same to sulphur.
- Step 3: swap seconds beside the owner's agent's line of about 2 s.
- Taking the file is the serving project's decision; this task withdraws nothing.

## State (06:35 PST)

- Written: read1760.py. To write: job1760.sh (procs list), send1760.sh, stage1760.sh. Nothing staged, no job sent yet.
- Next: stage in-pier + scripts on the box, run `luma` on task 1756's clips under `ttp lock --cpu yyz2-d30u08`,
  queue part A's job under `ttp lock yyz2-d30u08` detached.

## State at 06:41 PST
- Part A's device job runs detached since 06:36 PST: `t1760a` (send1760.sh a 570 a.txt), rc file tt-project/state/runs/6962/t1760a.rc, log .../t1760a.log; rows come to /home/smarton/fasth3/data/voice-cardfile/out/pier-{v1t,card}/.
- Step 2's luma read on task 1756's clips waits behind it: `t1760luma1` (boxluma1760.sh woman-v1t woman-card man-v1t man-card), rows to /home/smarton/fasth3/data/voice-cardfile/read/luma-<label>.jsonl. read1760.py's `H.window` / `H.still_mask` calls are untested: check the log first.
- Update of 06:39 PST: the three ROWS notes go to the serving project as replies on its note 353ba845240ffd5c (`ttp note --reply`).
- Part B, what the serving switch does (hotswap.py h3_dit_swap, read only): sets H3_TRANSFORMER_FILE / H3_TRANSFORMER_LAYOUT / TT_DIT_CACHE_DIR in the env; p.transformer_file, p.transformer_layout = base._transformer_file_from_env(); p._adaln_t_table from the file's curve table (comfy_pruned); p._pdd = p._read_pdd_heads(); tr = p._build_transformer(); reads the cache leaf's tensorbins (ttnn.load_tensor(path, device=None)); p.release_traces(); old_tr.deallocate_weights() and its AdaLN/state tensors freed; ttnn.to_device per parameter into the new module; tr._mark_loaded(); p._transformer = tr; p._adaln_plan = None. No re-warm: the next clip of each length runs eagerly, the one after captures a trace. With build=True and no leaf: p._prepare_transformer().
- Part C, the served two-pass recipe (h3.py TWO_PASS_ENV, read only): MINIMAX_H3_SAMPLER=lcm, MINIMAX_H3_LOWRES_SCALE=2/3, MINIMAX_H3_LOWRES_UPSCALE=learned, MINIMAX_H3_REFINE_STEPS=3, MINIMAX_H3_LOWRES_STEPS=8, num_inference_steps=9, MINIMAX_H3_LOWRES_UPSCALER=<upscaler.safetensors>. Serving runs reference jobs one pass at 6 forwards (two_pass_job needs kind != ref2v); the tree at 3dba04a274bc ignores the default low-res table for ref2va (to check: whether an explicit MINIMAX_H3_LOWRES_STEPS=8 is taken in ref2va).
- Card read 06:39 PST (https://huggingface.co/TenStrip/10Eros-Max): "Samples LCM/simple, 8-12 steps with 10% VSA sparsity or 13% SLA sparsity on all blocks with start at 0.2."; "Using an upscale pass like in the workflows is still optimal but single pass is better than the beta7 version."; "First pass MP resolution around 0.4-0.6 will produce better quality."; "The 8 step turbo covers 6-12 steps"; "No cache or spectrum if doing reference, they cause accuracy loss."; "with an option to reference audio for vocal timbres"; "Non-turbo full step audio will always be better than audio on turbo versions."; "12/3 shift, 8 step Euler/Simple or Er/SGM to start with on "8stepTurbo" versions". The card does not name the ref2va orthfix file, an upscaler, second-pass steps, a CFG value or a voice limit (gender, length).

## State at 06:48 PST
- Part A's device job `a`: rc 0, 320 s on the box (343 s with the send), ended about 06:42 PST. Clips in `$Q/out/pier-{v1t,card}`.
- Step 2's luma read on task 1756's clips (boxluma1760.sh): rc 0; rows in /home/smarton/fasth3/data/voice-cardfile/read/luma-{woman,man}-{v1t,card}.jsonl.
- New: post1760.sh / boxread1760.sh / spk1760.sh (task 1756's post chain with labels as arguments and read1760.py).
  Running detached since 06:47 PST: `t1760post-pier` (rc file in run 6962's folder): pier picture rows, sheets, bg, sound arrays, speaker measure.
- Next: luma table and `ROWS card luma:` (own note + reply on 353ba845240ffd5c); part B's driver drive1760b.py + procs/b.txt, one device job; `ROWS card moving:` when the pier read is back; part C.

## State at 06:55 PST

- `ROWS card luma:` sent 06:54 PST (own note; reply to the serving project filed as 149f4e5aac135b95). Table:
  /home/smarton/fasth3/data/voice-cardfile/table-luma.md (lumatable1760.py; rerun with `woman man pier`).
  Woman (still camera, 79-85% still): no darkening after frame 0 with either file; card 0.9-1.1 grey levels closer
  to the picture at frame 120 on all 9 clips. Man (moving camera): 6-10% still pixels, no valid fit; whole-frame
  card minus v1t at frame 120: anc -0.45/-2.05/-3.88, va +0.13/-0.50/-1.43, vb -0.13/-0.16/-2.06.
- t1760post-pier done rc 0 at 06:52 PST: pic-pier-*.jsonl, bg-pier.jsonl, measures.jsonl of both pier labels are
  under /home/smarton/fasth3/data/voice-cardfile/{read,out}.
- Update of 06:50 PST (order o729, message 5250) is task 1755's; only the box lock's order touches this task.
- Next: part A's rows (`ROWS card moving:` + reply on 353ba845240ffd5c), clips fetch and pairs for pier, then
  part B's driver drive1760b.py + procs/b.txt, one device job; then part C.

## State at 07:02 PST 12-13 (run 6962, end of this run: 8 compactions)

Done in this run:
- Step 1 of the 06:30 update (two replies), step 2 (`ROWS card luma:` + reply 149f4e5aac135b95, about 06:53 PST).
- Part A: device job `a` (rc 0, 320 s on the box, ended about 06:42 PST), picture rows, background rows, speaker
  rows, table `/home/smarton/fasth3/data/voice-cardfile/table-pier.md` (+ `.json`; `table1760.py`), luma table
  `table-luma.md` (`lumatable1760.py`), clips fetched (`fetch1760.sh`, 6 + 6 clips under `out/pier-{v1t,card}/clips`).
- `ROWS card moving:` sent 06:58 PST (text `tmp/rows-moving.txt`) and its reply to the serving project
  72c9b8f1ba815e26 on its note 353ba845240ffd5c (text `tmp/reply-moving.txt`; stored 1026 characters, 26 over the
  1000 line: filed, not refused; say so in the hand-off).
- Seed 43 frame 120 looked at (`read/stills-pier/s43/anc-s43-f120-v1t-card-va-f0.jpg`: v1t no sound, card no sound,
  card voice, v1t frame 0): the card's clip has pushed in on the backlit man and the sun has left the frame; v1t
  stays wide. Sharp, no smear, band, ghost or colour fault. The darker whole frame is content, not exposure.

Part A's result (cell moving-picture):
- Rule written first: card's frame-120 offset (tree's still pixels) more than 2.0 under v1t's: seed 42 no, seed 43
  yes on both clips (-8.86/-9.21 against -6.45/-6.47; frames 100-140 mean -9.09/-9.91 against -6.37/-6.34: a band),
  seed 44 no (card 3.1-3.7 brighter). 1 of 3 seeds: does not repeat by the 2-of-3 line.
- Luma fit on dark.py's still pixels (card 4-10% of the frame, v1t 20-35%, gain 0.99-1.04): offsets at frames
  0/8/24/120 means of 6 clips card -2.8/-2.5/-2.1/-1.6, v1t -3.8/-3.2/-3.4/-3.0; card closer to the picture at
  frame 120 on all 6; neither darker at 120 than at 0.
- Whole frame at 120 against the picture: card -7.3/-15.5/-8.1 (no sound), -7.9/-15.4/-8.1 (voice); v1t -4.5..-5.5.
- The card's file moves the camera 2.4 times as much (3.41/3.21 against 1.39/1.36 px): still flicker 2.25-3.08
  against 1.69-1.90 (P-A misses on every seed), windows too; background ratio 1.118 (no sound), 0.963 (voice).
- Similarity card 0.844/0.809/0.804, v1t -0.068/-0.004/0.106. Line words 11/11 both; card seed 42 says 25 words.
  Card's voice clips 7.8 dB quieter (RMS -28.4 against -20.6 dBFS), no clipping.
- Seconds a clip 13.21 both; with voice 13.36 both = 6 x 1.943 + 1.70 stages (residue 0.04).

Pairs done 06:59 PST (`t1760pairs-pier` rc 0, `pairs1760.sh`): 6 pairs pier-{anc,va}-s{42,43,44}.mp4 under
/home/smarton/fasth3/private/voice-ref/cardfile/pairs/ (1280x366, v1t left, card right, labelled; each plays
twice, with the left and then the right sound, as task 1756's pairs do). One frame looked at: labels right.
RATE note of 07:00 PST: swap rows about 07:55 PST, settings rows about 08:45 PST.
Hand-off of run 6962: done with a `continue:` follow-up for parts B and C (8 compactions).

Next steps (next run), in this order:
1. Part B (cell swap), one device job. Driver: copy `$Q/drive1756.py` (on the box; local copy via
   `ttp lock --cpu yyz2-d30u08 -- scp`) to `tt-project/t1760/drive1760b.py` with swap steps in the plan loop of
   `_run_plan` (`for c in PLAN:`, near line 1171), env `T1760_SWAP=<plan index>:<card|v1t>,...`, following the
   tree test's `switch()` (models/tt_dit/tests/models/minimax_h3/test_transformer_switch_minimax_h3.py lines
   263-293 at 3dba04a274bc; text in section "Part B" above/summary: set H3_TRANSFORMER_FILE, transformer_file and
   layout from `_transformer_file_from_env()`, `_adaln_t_table` from the file's CURVE_TABLE_KEY, `_pdd` from
   `_read_pdd_heads()`, `_build_transformer()`, `release_traces()`, each bucket state and `_request_state`
   `.warm = False`, old `deallocate_weights()`, `cache.load_model(new, **pipeline._transformer_spec())`,
   `pipeline._transformer = new`), each stage and the whole swap timed with `time.perf_counter()`, one `_row` per
   swap, post-swap clips with names of their own. procs/b.txt on the man's picture, voice A, one process on v1t:
   plan `wanc-s42,va-s42` + swap to card + `va-s42` twice (first clip after a swap runs eagerly, the second
   captures the trace) + swap back + `va-s42`. Twins: task 1756's out/man-card and out/man-v1t va-s42 (on the box).
   Stage with `ttp lock --cpu yyz2-d30u08 -- tt-project/t1760/stage1760.sh <driver path>`; send detached:
   `ttp detach t1760b --idle-ok "waits on the yyz2-d30u08 lock" -- tt-project/t1760/send1760.sh b 570 b.txt "swap"`.
   `ROWS card swap:` with the seconds beside the owner's agent's line of about 2 s, and the reply on 353ba845240ffd5c.
2. Part C (cells settings-8fwd, settings-2pass), at most two device jobs on the card's file from task 1756's
   noise: man `wanc-s42,vb-s42,vb-s43,vb-s44,va-s42,va-s43,va-s44`, woman `wanc-s42,va-s42,va-s43,va-s44` at 8
   forwards one pass (procs line forwards 8); two-pass keys (MINIMAX_H3_SAMPLER=lcm MINIMAX_H3_LOWRES_SCALE=2/3
   MINIMAX_H3_LOWRES_UPSCALE=learned MINIMAX_H3_REFINE_STEPS=3 MINIMAX_H3_LOWRES_STEPS=8, upscaler file under
   $T/models/upscaler) only if the tree at 3dba04a274bc takes them in ref2va (check near pipeline line 4362; else
   `cells_unrunnable` with that reason). `ROWS card settings:`.
3. Settle machine change entries 9915/9918 only when the folders are no longer needed (they still are).

## Task #1763, run 6975 (07:05 PST 12-13): parts B and C

Rule lines, written 07:14 PST 12-13 before any clip of parts B or C was opened (task #1756's lines V, W, P-*, S, Q hold):
- B-swap: the seconds of a swap are `whole_s` of the driver's `swap` row (wall clock around the tree test's switch
  steps, device sync included), given with its stages, the leaf load's hit or miss, host load and free memory.
  Beside it, the cost the queue sees: the first clip after the swap (no trace) and the second (trace capture), each
  minus the steady clip of the same file from task #1756 (card 13.31 s, v1t 13.27 s).
- B-twin: a post-swap clip is the swapped-in file's clip when its speaker similarity is within 0.05 of its twin's
  (man, voice A, seed 42: card 0.808, v1t 0.685), its words are 11/11 and its luma means at frames 0, 8, 24 and 120
  are within 1.5 grey levels of the twin's. A clip outside these is reported as a miss of the swap, with the look.
- C-voice: an arm takes the cross-gender voice when 2 of 3 seeds reach 0.68 (the spec's line), on each pair.
- C-picture: an arm clears the man's picture lines when the lines task #1756 missed pass on it: fixed-frame misses
  0 of the clips' rows, frame 120 not darker than the 6-forward line allows (P-B lines), background ratio at or
  under 1.10. Counted on the same seeds and voices as the 6-forward rows.
- C-seconds: seconds a clip beside the 6-forward rows (13.31 s) and the first+last twin (13.06 s); reconcile as
  per-step x forwards + stages.

Part B set-up (07:13 PST): `drive1760b.py` = the box's `drive1756.py` + `_swap` (made by `tmp/mk1760b.py`); procs/b.txt
one process `man-swap` (v1t, 6 forwards, plan wanc-s42, va-s42, [swap to card] va-s42-r2, va-s42-r3, [swap to v1t]
va-s42-r4). Job `b` sent 07:13 PST detached as t1763b (run 6975). The path timed is the tree test's: the leaf read
by `cache.load_model` from disk or page cache and placed plainly. Serving's `h3_dit_swap` differs: it keeps leaf
sets in host RAM, places through its fabric layout and frees the old DiT's state buffers itself, so its swap may
be faster than this row; the row is the tree path's.

Part C, two-pass cell (read 07:13 PST, code only): the tree at 3dba04a274bc runs no low-res first stage on a request
with reference audio rows: `_first_pass` (pipeline_minimax_h3.py line 4506) returns "its reference rows have no
low-res form" when `layout.num_condition_audio_rows` is not zero, and the request runs one pass at full size. So
`settings-2pass` is unrunnable for a voice reference job on this tree; serving's two_pass_job leaves reference jobs
out for the same reason.

### Part B result (task #1763, job b, 07:13-07:16 PST 12-13; rows /home/smarton/fasth3/data/voice-cardfile/out/man-swap/results.jsonl, job log jobs/b.log)

- Job b: rc 0 after 150 s (send 165 s), one process `man-swap`, host load 5.5-7.5, 481 GB of memory available.
- Swap v1t -> card file: 6.86 s (load_model 6.535, old object freed 0.201, build 0.060, release_traces 0.054, the rest 0.01).
  Swap card file -> v1t: 7.10 s (load_model 6.796, old object freed 0.199, build 0.040, release_traces 0.053, the rest 0.01).
  Both are over the owner's agent's line of about 2 s. Path: the tree test's switch (leaf set by cache.load_model, plain place).
- Clips (10 s, 1344x768, man, voice A, seed 42, 6 forwards): va-s42 on v1t 13.38 s; first after the swap to the card file
  15.77 s (steps 3.01 + 5 x 1.90; sections audio 1.68 s against 0.06 s); second 13.30 s (steady); first after the swap back 15.85 s.
  So the first clip after a swap costs 2.5 s more (0.9 s first step, 1.6 s sound decode whose trace release_traces drops),
  and the next clip is already steady: the tree captures in the first clip, not the second.
  One swap costs a voice job 9.3 s (to the card file) or 9.7 s (back), clip included.
- Rule B-twin: every clip is bit-identical to its twin of task #1756 (noise, latent, frames and sound sha256 equal):
  va-s42 = man-v1t va-s42, va-s42-r2 and -r3 = man-card va-s42, va-s42-r4 = man-v1t va-s42. Pass, stronger than the rule asks
  (similarity, words and luma are those of the twin by identity; no separate read needed).
- Sent 07:22 PST: `ROWS card swap:` note, and the reply to the serving project on its note 2b9d3a9ed93d77b2 (coordinator's
  update of 07:15 PST names that note; stored as 250ea79b24907502, 930 characters by wc -m). Obligation o740 progress recorded.
- Serving's own h3_dit_swap keeps leaf sets in host RAM and the audio traces: its number on f201 may be lower; not measured here.

### Part C state at 07:23 PST

- settings-2pass: unrunnable on the tree at 3dba04a274bc for voice reference jobs (`_first_pass`: audio reference rows have no
  low-res form; the refine pass is dropped with it, pipeline lines 3320-3333).
- Job c (procs/c.txt: man-card8 = wanc, vb x 3, va x 3; woman-card8 = wanc, va x 3; 8 forwards, one pass, tree's default
  sampler Euler) queued 07:19 PST as detached t1763c (tmp/c1763.sh: stage, then send1760.sh) behind task #1761's job.
- Job d (procs/d.txt, not sent yet; send only when c is done and no other task waits): the card's sampler (MINIMAX_H3_SAMPLER=lcm)
  at 8 forwards, same clips (man-card8l, woman-card8l), and 12 forwards on the cross-gender clips (man-card12l). This is the
  second device job part C allows; it stands in for the runnable part (the sampler) of the two-pass recipe.
- Post chain per job: `post1760.sh man8 man man-v1t man-card8` and `post1760.sh woman8 woman woman-v1t woman-card8` (new keys;
  A is the v1t label), then tables from a shadow data dir S (S/out/<pic>-card -> out/<pic>-card8, S/read/pic-<pic>-card.jsonl ->
  read/pic-<pic>-card8.jsonl, S/read/bg-<pic>.jsonl -> read/bg-<key>.jsonl): `python3 table1760.py S man woman --json f` and
  `python3 lumatable1760.py S/read f.md man`. Clips by fetch1760.sh.

## Task #1763 state at 07:30 PST 12-13 (run 6975, 4th compaction)

- Job c (procs/c.txt: card file, 8 forwards, Euler; man vb+va seeds 42-44, woman va seeds 42-44) was staged at 07:26 PST
  and waits for the device lock behind task #1761's second job (holder since 07:26 PST). Detached as t1763c
  (run dir 6975: t1763c.log, t1763c.rc).
- Detached chain t1763chain (tmp/chain1763.sh, run dir t1763chain.log/.rc): waits for t1763c.rc; then the two reads
  `post1760.sh man8 man man-v1t man-card8` and `post1760.sh woman8 woman woman-v1t woman-card8` (logs
  t1763post-<key>.log, marker t1763cposts.done); job d (procs/d.txt: the card's LCM sampler at 8 forwards on the same
  clips, 12 forwards LCM on the man's cross-gender clips; log t1763d.log, rc t1763d.rc) only if job c ended with 0;
  then the reads man8l, woman8l, man12l (marker t1763dposts.done).
- Next step by hand once t1763cposts.done exists: shadow data dir D/c8 (out/<pic>-card -> out/<pic>-card8,
  read/pic-<pic>-card.jsonl -> pic-<pic>-card8.jsonl, read/bg-<pic>.jsonl -> bg-<key>.jsonl, v1t's files as they are),
  `table1760.py D/c8 man woman --json` and `lumatable1760.py D/c8/read <out.md> man`; note `ROWS card settings:` and the
  reply on the serving project's note 2b9d3a9ed93d77b2 (under 950 characters); obligation o740 progress; result.json.
  The same for job d's labels (card8l, card12l) once t1763dposts.done exists.
- Cell settings-2pass: unrunnable on the tree at 3dba04a274bc (reason in the part C section above).

## Task #1763 state at 07:40 PST 12-13 (run 6975, 5th compaction): card level (message 5301) and the chain

Message 5301 (the owner's word via the owner's agent): the quieter voice clips of the card's file must be fixed before
users get it; say whether it is the file's own level or our settings. `RATE: card level 08:15 PST` was sent.

(i) Loudness rows (BS.1770 through torchaudio.functional.loudness on the saved float waveforms, 32 kHz; a full-scale
997 Hz sine on both channels reads -0.27 LUFS, the same offset for both files): `tmp/lufs1763.py` (through stdin on
yyz2-c31u02, nice 19) and `tmp/leveltable1763.py`; rows in /home/smarton/fasth3/data/voice-cardfile/level/
(level-6fwd.out, level-6fwd.md; 48 clips: man, woman, pier, both files).
Card minus served file in LUFS, mean (min..max) over seeds 42-44:

| picture | no voice reference | voice A (male) | voice B (female) |
|---|---|---|---|
| man | +2.19 (+0.29..+3.38) | -4.96 (-5.67..-3.84) | +1.30 (+0.07..+2.84) |
| pier | +1.10 (+0.42..+2.07) | -7.84 (-8.39..-6.85) | not run |
| woman | -1.04 (-1.16..-0.91) | -2.65 (-3.84..-1.78) | -3.26 (-4.51..-2.46) |

Mean LUFS card / served: man none -10.83/-13.03, A -24.06/-19.10, B -12.84/-14.13; pier none -10.96/-12.06,
A -22.75/-14.91; woman none -17.75/-16.71, A -20.95/-18.30, B -18.54/-15.27.
The reference clips' own level (read 07:33 PST on yyz2-c31u02): voice A -24.44 LUFS, peak -8.0 dBFS; voice B
-19.30 LUFS, peak -1.82 dBFS; voiceA-2nd -21.61 LUFS, peak -6.72 dBFS.
Read: the gap is not one level of the file. With no reference the card's file is as loud as the served file or louder.
With a reference its clips sit near the reference's own level where it takes the voice (A: -24.1, -22.8, -21.0 against
-24.4; woman with B -18.5 against -19.3); the served file stays nearer its own level. A flat gain equal to the mean gap
would clip (pier A: peak +3.45 dBFS after +7.84 dB; woman B +2.76; woman A +0.54).

(ii) Settings (code read at 3dba04a274bc): the sound path is the same code and the same values for both files: no
audio guidance, no reference strength, no normalize, gain or limiter anywhere (clamp at the vocoder end, clip at
export, AAC stereo 32 kHz); the audio decoder and vocoder come from the shared audio_vae folder, not from the
swapped file. The reference clip is passed at its own level (packing_ref2va.py:568-593, 692-704; references.py:
183-221, 318-328). The only difference between the two jobs is the transformer file. The model card names no volume or
normalize step and no audio setting beyond sampler and steps (LCM/simple 8-12 steps, an upscale pass).

(iii) The check: job e (procs/e.txt; tmp/e1763.sh, tmp/stagegain1763.sh, tmp/gain1763.py): voice A's reference at
+7 dB (a copy made on the box, $Q/in-man/voiceA-ref-p7.wav, peak -1.0 dBFS, about -17.4 LUFS), same noise, 6 forwards:
man-cardp7, pier-cardp7 (card's file) and man-v1tp7 (served file), va-s42..44 each. Rule, written before the clips
exist: it is the reference's level (a setting of ours: the reference is passed un-normalized) when the card's clips
come up by at least 4 dB of the 7 on both pictures with the similarity within 0.05 of the rows on record; it is the
file's own level when they move by under 2 dB; between the two: mixed, both named.

Chain: the first chain (tmp/chain1763.sh) was stopped by its pid at 07:38 PST, before job c ended, and replaced by
tmp/chain1763b.sh (detached as t1763chainb): job c's reads, then job e and its reads, then job d (LCM arms) and its
reads. Markers in the run dir: t1763c.rc, t1763cposts.done, t1763e.rc, t1763eposts.done, t1763d.rc, t1763dposts.done.

Next steps: (1) when t1763cposts.done exists: the shadow-dir tables for card8 (table1760.py, lumatable1760.py), the
level rows of man-card8 and woman-card8 (lufs1763.py with those labels, leveltable1763.py with level-6fwd.out too),
`ROWS card settings:` and the reply on 2b9d3a9ed93d77b2; (2) when t1763eposts.done exists: lufs1763.py on man-cardp7,
pier-cardp7, man-v1tp7 against the rows on record, the similarity from D/out/<label>/measures, `ROWS card level:` and
the note on 2b9d3a9ed93d77b2 (verdict; what serving does; the camera-motion point for its A/B on f201); (3) job d's
rows when t1763dposts.done exists; (4) obligation o740 progress, tp-commit, result.json.

## Task #1763 state at 07:52 PST 12-13 (run 6975, 8th compaction: hand-off `waiting` on the chain)

Done since 07:40 PST:
- Job c (card file, 8 forwards, Euler, one pass) ended rc 0 at 07:38:53 PST (job 318 s; load1 5.57-6.70). Seconds from `out/<label>/results.jsonl`:
  man va-s42/43/44 17.32/17.12/17.13 s; man vb-s42/43/44 17.37/17.15/17.16 s; woman va-s42/43/44 17.41/17.16/17.14 s.
  First step 2.13-2.16 s, the other seven 1.908-1.914 s each; stages encoder 0.33, vae_encode 0.01 (0.19 on an arm's first clip), audio 0.06, vae 1.19.
  reconcile (steady clip): 2.13 + 7 x 1.909 = 15.50 s denoise + 1.59 s stages + 0.04 s untracked = 17.13 s.
  gap: 17.14 s against the first+last twin's 13.06 s = 4.08 s over (line 0.5 s); against the 6-forward card rows (13.32 s) +3.82 s = 2 x 1.909 s. Open cut: none that keeps 8 forwards; 6 forwards is the served count.
- Similarity, words, picture lines and level of job c's clips: NOT read yet. Its posts (in the chain) were still waiting for a cpu hold of the box at 07:49 PST (task #1761's device jobs hold it back to back).
- Card's ComfyUI workflow read (LokkenJP/TenEros_Max_optimized_learned, folder SampleWorkFlowTwoPassOptimized/Newer Ref2va ErosMax, the three current JSONs, through a web-fetch subagent): no volume, gain, normalize, loudness or limiter node on the reference audio or on the output audio; no strength on audio references; `lcm` sampler, `simple` scheduler, 8 steps, shift video 12 / audio 3, BasicGuider (no cfg, no audio guidance), SLA sparsity keep 13 %, start 0.2; second pass: latent upscaler, `linear_quadratic`, 3 steps, denoise 0.3; the saved audio is decoded from pass 1. So the card's workflow passes the reference at its own level as we do: on level no setting of ours differs from the card's. What differs: LCM against our Euler, 8 against our 6 forwards, the second pass (picture only; unrunnable for reference jobs on our tree).
- Helpers: `tmp/shadow1763.sh <suffix> <pic>...` (tables of an arm through a shadow dir), `tmp/simrows1763.py <data dir> <label>...` (sA, sB, words, seconds per clip).

Chain `t1763chainb` (detached; log and rc in tt-project/state/runs/6975/) still runs: c posts -> `t1763cposts.done` -> job e (+7 dB reference check) -> `t1763eposts.done` -> job d (LCM 8 and 12 forwards) -> `t1763dposts.done`.

Exact next steps (the wake):
1. After `t1763cposts.done`: `python3 -I tt-project/t1760/tmp/simrows1763.py $D man-card8 woman-card8 man-card woman-card` (rule C-voice: man vb-s42..44 by sB, woman va-s42..44 by sA, 2 of 3 at 0.68); `tt-project/t1760/tmp/shadow1763.sh 8 man woman` (picture lines: fixed-frame misses, frame 120 luma, background ratio against 1.10); level rows with lufs1763.py on yyz2-c31u02. Note `ROWS card settings:` and the reply on 2b9d3a9ed93d77b2 (under 950 characters).
2. After `t1763eposts.done`: lufs1763.py for man-cardp7 pier-cardp7 man-v1tp7 against man-card pier-card man-v1t (va-s42..44): dB of the 7 that come through, peaks, similarity within 0.05; apply the rule above (>= 4 dB: the reference's level; < 2 dB: the file's own level). Note `ROWS card level:` and the note on 2b9d3a9ed93d77b2 with the verdict.
3. After `t1763dposts.done`: `shadow1763.sh 8l man woman`, `shadow1763.sh 12l man`, simrows; a second settings note.
4. `ttp obligation receipt o740` once the settings rows are delivered and checked; result.json with cells swap, settings-8fwd; settings-2pass unrunnable.

## Task #1763 state at 07:56 PST 12-13 (run 6975 hand-off: `waiting` on job e's rows)

- Settings rows of the 8-forward arm are read and delivered (07:52 PST): note `ROWS card settings:` and reply 79fdfccebf78e950 on the serving project's thread 2b9d3a9ed93d77b2. Cross-gender voice not taken (man+female voice sB 0.032/0.040/0.014; woman+male voice sA 0.060/0.132/0.102; 0 of 3 at 0.68 on both); man+male voice 0.767/0.823/0.735; words 11 of 11 on all 9 clips; 17.14 s a clip. Man's picture, voice arms: 8 line misses against 13 at 6 forwards (P-A va sf s43, P-B2 va-s42 f24, P-B1 va-s44 f120 -3.08, P-A vb sf s43, P-A vb wl s43, P-B2 vb-s42 f8 and f24, P-B1 vb-s44 f120 -4.35); background ratio va 1.052, vb 1.013 (line 1.10; 6 forwards va 1.185): passes now. Rule C-voice: not taken. Rule C-picture: not cleared. Sound: clipped share 0; man va RMS -27.2 dBFS against v1t -22.6. Table: /home/smarton/fasth3/data/voice-cardfile/c8/table.md (made by `tmp/shadow1763.sh 8 man woman`; in it "card" means the 8-forward arm).
- Not done for the 8-forward arm: the luma fit (`boxluma1760.sh man-card8`, then `shadow1763.sh 8 man woman` again), the side-by-side look at the sheets, LUFS rows of man-card8/woman-card8.
- Card level: interim sent (07:54 PST): note `ROWS card level (interim ...)` and reply f8e26df23a5d11d1 on 2b9d3a9ed93d77b2 (with the camera-motion point for the A/B on f201). The verdict note is still owed: after job e's rows, by the rule written above.
- Job e took the box lock at about 07:50 PST; job d follows it in the chain.
- Obligation o740: progress recorded 07:54 PST; the receipt is owed once the LCM rows and the level verdict are delivered and checked.

## Task #1763 hand-off of run 6975 at 07:55 PST 12-13 (status waiting)

- Job e (voice A's reference at +7 dB; man-cardp7, pier-cardp7, man-v1tp7) ended rc 0 at 07:51 PST after 349 s
  (load1 33.19 at the first arm's end, 9.85 and 9.05 at the next two). Its results.jsonl are local; its reads
  (measures.jsonl, wavs on yyz2-c31u02) come from the chain's e posts (marker t1763eposts.done in run dir 6975).
- The chain t1763chainb goes on to job d (LCM at 8 and 12 forwards) and its reads (marker t1763dposts.done).
- result.json of run 6975 is written: waiting, probe on t1763eposts.done or t1763chainb.rc.
- Next steps for the wake, in order: the level verdict from job e (rule above), the note `ROWS card level:` and the reply
  on thread 2b9d3a9ed93d77b2; job d's rows; the luma fit and the look of the 8-forward clips; the o740 receipt.

## Task #1763 state at 08:08 PST 12-13 (run 6984): card level verdict delivered, job d's reads running

- Level verdict (order o759): **a setting of ours**, not the file's own level. The voice reference clip is passed
  un-levelled, and the card's file follows its level about 1:1 (0.95 dB out per dB in). Job e (voice A's reference
  -24.44 -> about -17.4 LUFS, peak -1.0 dBFS; same noise, 6 forwards, seeds 42/43/44):
  man card -24.67/-24.09/-23.43 -> -17.43/-17.14/-17.40 LUFS (mean +6.74 dB of the 7), peaks -0.25/-0.71/-0.42 dBFS,
  sA 0.808/0.816/0.759 -> 0.823/0.823/0.796; pier card -24.07/-22.11/-22.07 -> -16.82/-15.67/-15.95 (+6.60),
  peaks 0.00/0.00/-0.12 dBFS (1 sample at full scale on s42 and s43), sA 0.844/0.809/0.804 -> 0.782/0.809/0.807
  (s42 -0.062, the one miss of the within-0.05 clause; all over 0.68); man v1t -20.83/-18.42/-18.06 ->
  -17.02/-15.26/-14.70 (+3.44), sA 0.685/0.535/0.620 -> 0.735/0.565/0.698. Seconds a clip 13.29-13.55 s.
  Table: `$D/level/level-p7.md`; rows `$D/level/level-p7.out`.
- Least-change fix: a loudness target on the uploaded voice clip at the serving project's input step, voice jobs
  only; no tree change, no export change, v1t not touched. Target -20 LUFS on the reference (an estimate from the
  slope, not run): card clips about -19.8 LUFS (man), -18.6 (pier), peaks about -2.7 dBFS (man), -2.7/-1.1/-0.5 (pier).
  Measured clean point: voice B at its own -19.3 LUFS -> woman card -18.5 LUFS, peak -0.5 dBFS, none at full scale.
  Export alternative: each clip to -20 LUFS, peaks at most -1.17 dBFS on the 9 clips where the card takes the voice,
  no limiter needed; a flat +7.8 dB gain clips (pier +3.5 dBFS).
- Delivered about 08:03 PST: own note `ROWS card level (final ...)` (text: tmp/rows-level.txt) and the reply
  6f327587964928d8 on the serving project's thread 2b9d3a9ed93d77b2 (text: tmp/reply-level.txt). Progress on o759
  recorded (its text says 08:14 PST by mistake; the send was about 08:03 PST).
- No confirm job run for the -20 LUFS reference: named as a follow-up (one job, about 350 s on yyz2-d30u08).
- Coordinator update of 08:00 PST: two passes for reference jobs are not built in this task, no code change.
- LUFS of the 8-forward arm (`$D/level/level-c8.out`): man-card8 va -24.46/-23.73/-23.08 (mean -23.76; 6 forwards
  -24.06), vb -13.06 mean; woman-card8 va -20.85 mean (6 forwards -20.95). The forward count does not move the level.
- Job d (LCM at 8 and 12 forwards, card file) ended rc 0 at 08:02 PST after 506 s (531 s with the send; box-hours
  recorded by send1760). Its reads (chain's d posts) run; marker t1763dposts.done in run dir 6975.
- Next: step 3 above (simrows, `shadow1763.sh 8l man woman`, `shadow1763.sh 12l man`, lufs rows of the LCM arms), the
  second `ROWS card settings:` note and reply, o740 receipt, result.json in run dir 6984.

## Task #1763 final state at 08:15 PST 12-13 (run 6984): all rows delivered, hand-off `done`

- Job d's reads done (`$D/c8l/table.md`, `$D/c12l/table.md`, `luma.md` beside each, `$D/level/level-lcm.out`).
  The card's LCM sampler, card file, one pass, same noise as the 6-forward clips:
  - LCM 8: man + male voice sA 0.776/0.773/0.755 (3 of 3 at 0.68); man + female voice sB 0.009/0.105/0.053 (0 of 3);
    woman + male voice sA 0.065/0.128/0.186 (0 of 3). LCM 12: man + female voice sB 0.018/0.076/0.068 (0 of 3).
    The 11 line words in order on all 12 clips; 7 of 12 add words (17-28 said).
  - Man's picture lines: LCM 8 has 11 misses (Euler 8: 8, 6 forwards: 13), background ratio with the male voice
    1.305 (line 1.10); LCM 12 (female-voice arm only) 8 misses (Euler 8 on that arm: 5), background 1.105.
    Woman LCM 8 background 1.012. Still-pixel luma fit at frame 120, card minus v1t: -1.56..+2.25 grey levels.
  - Seconds a clip, same voice again: LCM 8 17.90 s (man) / 17.91 s (woman) = 2.29 + 7 x 2.00 + stages 1.61;
    LCM 12 26.36 s = 2.30 + 11 x 2.04 + 1.59; first+last twin 13.06 s, so +4.84 s and +13.30 s (line 0.5 s).
    Host load1 reached 36.6 during job d: the 0.1 s a forward over Euler (1.91 s) is not split from the load.
  - Level: unchanged by sampler or forward count (man va -24.93 LUFS at LCM 8, -23.76 Euler 8, -24.06 at 6).
  - Look (seed 44 sheets, frames 0, 8, 24, 120, last, beside v1t): same man, sharp face, no break or smear.
- Conclusion of part C: no setting of the card's own that one pass can run takes the cross-gender voice or clears
  the man's picture lines. Voice jobs stay at 6 forwards Euler; no new request keys for serving.
  Two passes: not runnable (`_first_pass` refuses reference rows on tree 3dba04a274bc; coordinator 08:00 PST: not
  built in this task).
- Delivered 08:08 PST: own note `ROWS card settings (LCM sampler ...)` (tmp/rows-lcm.txt) and reply fc262e3fbc180417
  on the serving project's thread 2b9d3a9ed93d77b2 (tmp/reply-lcm.txt). Receipts recorded for o740 and o759.
- Pairs of the settings arms (seed 44; left v1t at 6 forwards, right the card's file under the setting):
  `tmp/pairs1763.sh`, detached as t1763pairs in run dir 6984; output
  /home/smarton/fasth3/private/voice-ref/cardfile/pairs/{man-card8-va,man-card8-vb,man-card8l-va,man-card8l-vb,man-card12l-vb,woman-card8l-va}-s44.mp4.
- Left open: machine change entries #9915 (yyz2-d30u08 /mnt/raid/smarton/fasth3-d30u08/t1756) and #9918
  (yyz2-c31u02 /mnt/raid/smarton/fasth3-t1756), both end 2026-12-16 04:06 PST; the clips of all arms stay there
  until then. Not run: the confirm job for the -20 LUFS reference target (follow-up in the hand-off).

## Rule block of 08:32 PST 12-13 (run 6984): card level proof (message 5314, order o772), written before any clip

Order: the loudness fix goes on the reference clip at intake with one target; proven here first. Job f on yyz2-d30u08:
card file, 6 forwards Euler, the noise of the rows on record, seeds 42-44, fitting cases only (man + voice A,
pier + voice A, woman + voice B). No seconds are measured. No line below is rewritten after the clips.

The one target: **-21.5 LUFS** for both reference clips (BS.1770 integrated, as read on 12-13: voice A -24.44,
voice B -19.30), reached with a flat gain: voice A +2.94 dB, voice B -2.20 dB (`tmp/level1763.py`, 16-bit PCM, made
on the box from the files already there; the same as ffmpeg `volume=<gain>dB` after a loudness read).
How it is taken from the twins: the nine twins (served v1t clip, same picture, voice and seed, `level/level-6fwd.md`)
read -20.83 to -13.80 LUFS (case means man -19.10, pier -14.91, woman -15.27; mean of nine -16.43). The number used
is the quietest twin clip, -20.83 (man, seed 42), lowered 0.7 LU for the peak line: today's card clips have a crest
(peak minus LUFS) of 16.1 to 18.8 dB and sit -0.2 to +2.4 LU around the reference's level, so a clip above about
-19.8 LUFS goes over -1 dBFS; at -21.5 the highest forecast peak is pier seed 44 at -1.45 dBFS (today -4.39 at -24.44,
slope 1) and woman seed 44 at -2.7 (today -0.5 at -19.30).

Lines, pass or miss per clip (9 clips):
- **similarity**: each clip at 0.68 or more (man and pier by sA, woman by sB, the span value as in today's rows); and
  each case's 3-seed mean no lower than today's mean minus today's seed spread (max minus min of the 3 seeds at
  6 forwards): man 0.794 - 0.057 = 0.737; pier 0.819 - 0.040 = 0.779; woman 0.678 - 0.044 = 0.634. Today's clips:
  man 0.808/0.816/0.759, pier 0.844/0.809/0.804, woman 0.680/0.698/0.654 (woman seed 44 is under the bar today,
  before any levelling).
- **loudness**: each card clip within 1.5 LU of its twin as measured today: man -20.83/-18.42/-18.06,
  pier -15.68/-15.26/-13.80, woman -15.75/-15.25/-14.82 (seeds 42/43/44).
- **peak**: each clip at or under -1.0 dBFS, sample peak (largest sample of the saved 32 kHz waveform; not true
  peak, which can read a few tenths of a dB higher).
Words (the 11-word line) are read per clip; fewer than 11 is reported, it is not one of the three lines.

Forecast, written before the job: peak holds on 9; similarity as today (woman seed 44 at risk); loudness holds on
about 1 of 9 (man seed 42), man seeds 43/44 about 2.5 LU under, pier and woman 4 to 7 LU under their twins. Reason: the
twins span 7.0 LU across the cases while card clips at one reference level sit within about 2.6 LU of each other, so
no single target holds the loudness line on all nine. By the same forecast the target with the most loudness cells is
-17.2 LUFS (7 of 9), and at -17.44 (job e, voice A) all six clips were over the peak line (-0.71 to 0.00 dBFS).

Extra arm in the same job, read but not part of the three lines' verdict (it tests the added step the order names,
a peak limit at intake): pier + voice A at +7 dB (-17.44 LUFS before the limit) with the reference's peaks limited to
-6.0 dBFS (look-ahead 5 ms, release 50 ms, `tmp/level1763.py`), label `pier-cardlim`, against `pier-cardp7` of job e
(same level, no limit: LUFS -16.82/-15.67/-15.95, peaks 0.00/0.00/-0.12 dBFS, sA 0.782/0.809/0.807). It passes as the
added step only if each of its clips is at or under -1.0 dBFS with its LUFS within 1.5 LU of its twin and sA at 0.68
or more.
Second target: run only if job f's rows contradict this forecast in a way that names a better single target, and
only as one more job of at most 600 s.

Next steps (exact): `tmp/chain1763f.sh` detached as t1763fchain (stage + levelled references under a cpu hold, job f
through send1760.sh, post1760.sh reads, lufs1763.py on yyz2-c31u02, `tmp/proof1763.py` table at
`$D/level/proof-t.md`); marker `tt-project/state/runs/6984/t1763fposts.done`. Then the notes `ROWS card level proof:`,
the reply on thread 2b9d3a9ed93d77b2, `SENT card level proof:`, the README section for the six settings pairs in
/home/smarton/fasth3/private/voice-ref/cardfile/README.md, final notes, hand-off.

## State at 08:31 PST 12-13 (run 6984): level proof chain waits for the box

- The rule block above was written at about 08:26 PST by the clock (its header says 08:32 PST), before any clip; commit 570de1031034.
- Chain `t1763fchain` started detached 08:27 PST: `tt-project/t1760/tmp/chain1763f.sh` (stage the levelled references on the box, job f, reads, loudness rows, proof table). At 08:30 PST its stage step still waits for the cpu hold of yyz2-d30u08 behind another project's job (run 26732, since 08:26 PST). No job f yet, no clip yet.
- `RATE: card level proof 09:15 PST` sent 08:29 PST.
- Files of the chain in `tt-project/state/runs/6984/`: `t1763fchain.log`, `t1763fchain.rc`, `t1763stage-f.log` (3 `level` lines and the sha lines), `t1763f-<n>.log`, `t1763f.rc` (job rc), `t1763post-<key>.log`, `t1763fposts.done`.
- Next, once `ttp detach --check tt-project/state/runs/6984/t1763fchain.rc` passes:
  1. `t1763fposts.done` says `stage failed` or `t1763f.rc` is 7 or 75: `ttp lock --probe yyz2-d30u08`, then start the same chain again detached (finished procs are skipped). A hung or killed job: one urgent note to Quad. A failed job: its last 20 log lines and first error line.
  2. Read `/home/smarton/fasth3/data/voice-cardfile/level/proof-t.md` (last line `PROOF {json}`); judge the three lines by the rule block, unchanged.
  3. Note `ROWS card level proof:` (target -21.5 LUFS, gains +2.94 dB voice A and -2.20 dB voice B, tool `tmp/level1763.py`; three lines per case and seed; verdict; the extra arm `pier-cardlim`; a miss with its numbers and the nearest target or the one added step).
  4. Reply on thread 2b9d3a9ed93d77b2 (at most about 1000 characters, ends `[Authored by AI]`): the target if it holds, or what misses; the -20 LUFS of the 08:03 PST note was an estimate; which number is proven. Then note `SENT card level proof: <note id> <HH:MM PST>`.
  5. Final notes section, `tp-commit`, `tp-commit --check`, result.json (cells `swap`, `settings-8fwd`; `settings-2pass` unrunnable; `no_push`).

## Level proof read and delivered, 08:53 PST 12-13 (run 6997): does not hold (loudness)

- Job f ran clean (rc 0, sent 08:42 PST, reads done 08:45 PST; 12 clips, 13 loudness rows with the self-test). Table
  `/home/smarton/fasth3/data/voice-cardfile/level/proof-t.md`, raw rows `level-t.out` beside it.
- Verdict by the rule block of 08:32 PST, lines unchanged, target -21.5 LUFS on both references:
  peak 9 of 9 (-4.57 to -1.68 dBFS, sample peak); similarity 8 of 9 at 0.68 or more, all three case means inside
  their floors (man 0.794 against 0.737, pier 0.823 against 0.779, woman 0.695 against 0.634; the one clip under the
  bar, woman seed 44 at 0.661, was 0.654 before levelling); loudness 1 of 9 (man seed 42 at -1.39 LU; man 43/44
  -2.64/-2.55, pier -5.13/-5.73/-5.64, woman -4.62/-4.50/-6.76). The rows match the forecast written before the job.
- Read of the rows: card clips at the -21.5 reference sit at -22.22 to -19.44 LUFS (mean -20.76; 0.72 under to 2.06
  over the target); the twins sit at -20.83 to -13.80 (mean -16.43, 7.0 LU wide, at most 6 of 9 inside any 3 LU
  window). So no single target, at intake or at export of the card file alone, holds "within 1.5 LU of the twin" on
  all nine. By the measured offsets: about -17.2 LUFS puts the card mean on the twin mean and holds 5 of 9 (the
  forecast's 7 of 9 was an estimate; measured it is 5); -16.2 to -15.55 holds 6 of 9 with the man 2.5 to 4.5 LU over
  his twin. Smallest room to -1 dBFS at -21.5 is 0.68 dB (pier seed 44): highest safe target with no limit about -20.8.
- Extra arm `pier-cardlim` (+7 dB, reference peaks limited to -6 dBFS; the limited reference is about -18.2 LUFS by
  its rms change): peaks -2.89/-2.49/-2.46 dBFS (0.00/0.00/-0.12 with no limit), sA 0.804/0.817/0.810, clips
  -17.76/-17.03/-17.51 LUFS, 2.08/1.77/3.71 LU under the twin. By its own pass rule it does not pass as the added
  step (loudness 0 of 3), but it lifts the peak objection to a higher target and keeps similarity.
- Second target: not run. The 08:32 clause allows it only if job f contradicts the forecast; it confirmed it, and no
  single target can turn the miss into a pass. Named as a follow-up that starts only on the owner's agent's word
  about the loudness line: about -17.2 LUFS with the -6 dBFS limit on the 9 fitting clips, one job of at most 600 s.
- Notes sent: `ROWS card level proof:` 08:52 PST (text `tmp/rows-proof.txt`); reply to the serving project on thread
  2b9d3a9ed93d77b2, note 2e8c483f9915005d, 08:52 PST (text `tmp/reply-proof.txt`, 979 characters); `SENT card level
  proof:` 08:53 PST. No `ttp notify`. No seconds measured in the proof.
- Left open for the owner's agent: the loudness line (against the twin it cannot be held by one target; against one
  fixed level -21.5 holds as run). The card file stays off for users.
- Machine change 9915 (folder t1756 on yyz2-d30u08, ends 12-16 03:57 PST) stays open: the follow-up job would use the
  inputs and clips there. Box hours of job f were written by send1760.sh.

## Rule line for card level 2 (task 1773), written 09:17 PST 12-13, before any clip of it

- Order: message id 5339 (09:01 PST 12-13, the owner's word via the owner's agent), point 1, verbatim: "Loudness
  (#5335): agreed, judge against one fixed level, not the twin. Voice clip to -17.2 LUFS with the -6 dBFS peak
  limit, at intake. Lines for the man and woman job: clip loudness between -19 and -15 LUFS, clip peak at or under
  -1 dBFS, fitting voice at 0.68 or more (woman seed 44 no lower than its 0.65 before levelling). If they hold, give
  the serving project the target as a setting and it builds the intake step; the card file goes to its f201 A/B
  after that. No loudness step at export."
- The three lines, each read per clip on the card file's clips (6 forwards, seeds 42-44, same noise as the rows of
  task 1756 and task 1763):
  (L) each clip's integrated loudness between -19 and -15 LUFS (both ends inside);
  (P) each clip's sample peak at or under -1.0 dBFS;
  (S) fitting-voice similarity 0.68 or more on each clip (voice A for the man, voice B for the woman), with woman
      seed 44 no lower than 0.65.
- 'Holds' means all three lines on each of the 6 man and woman clips. One clip outside one line: 'does not hold',
  with the line and the clips that miss, and no target named as proven. The pier's 3 clips with voice A at the same
  setting are rows beside, not part of the verdict.
- The setting as run: each reference (voice A, voice B) gets a flat gain and then the peak limiter at -6 dBFS (the
  limiter of task 1763: 5 ms look-ahead, 50 ms release); the gain is the one at which the limited file reads
  -17.2 LUFS (within 0.05 LU), so the file the model gets reads -17.2 LUFS with its sample peak at or under
  -6 dBFS. A flat gain after the limit is not used: it would lift voice A's peak to about -0.8 dBFS and undo the
  limit. The gain, the limited file's loudness and peak, and its sha go in the stage log.
- Measures as in task 1763: integrated loudness (BS.1770, torchaudio) and sample peak on the saved 32 kHz waveform
  of each clip, speaker similarity as in task 1756's rows. No seconds are measured or reported.
- This block is not rewritten after clips. One job of at most 600 s (body 570 s) on yyz2-d30u08 under its lock.
