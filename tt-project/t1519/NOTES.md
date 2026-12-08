# Task 1519: ErosMax picture-referenced colour gain on pan clips

Question: does the picture-referenced colour gain (ltx-rt e1004b93bcb6, key
`MINIMAX_H3_CHROMA_PICTURE_REF`, on by default for ErosMax v1t two-pass start-picture
clips at 10 s 1344x768) make the background of clips with a moving camera read or look
worse than the same clip without it?

## Pass lines (written 2026-12-08 10:50 EST, before any clip of this task was opened; never rewritten)

1. Background-stability measure (tool: /home/smarton/fasth3/private/background-stability/TOOL):
   the key-on clip is not worse than its key-off twin by more than two key-off renders of
   one seed (seed 44) differ from each other. Read on swim_mean and on static_frac of the
   clip's own rows (`--one` per clip, and the pair row's ratio_own with the key-off clip in
   the dense place): |key on - key off| <= |key-off render 1 - key-off render 2| of seed 44
   for a miss to be called; "worse" means swim_mean higher or static_frac lower.
2. VBench background consistency: key on within 0.005 of the key-off twin (on - off >= -0.005).
3. By eye on the playable pair (key off left, key on right) and its frame-difference videos:
   no swim, no pulse and no colour step in the key-on clip that the key-off clip does not have.

Verdict: `PAN: holds` only if all three hold on all three seeds (42, 43, 44); otherwise
`PAN: misses <which line>` with the rows. A first-pass miss is reported, never dropped.
A number is quoted only after the difference videos and crops show the same thing.

## Plan (written before the first submit)

- Clips: ErosMax v1t (`/home/sulphur/models/v1/v1t.safetensors`), two passes as served
  (arm 2p: 8 small + 3 full forwards, LCM, learned upscaler), start picture of task 1487's
  pan request (case ex2, `ex2-first.png`, the beach-bar clip), 10 s 1344x768.
  Seeds 42, 43, 44: one clip with the key on (arm 2p) and one with
  `MINIMAX_H3_CHROMA_PICTURE_REF=0` (arm po) from the same noise; a second key-off
  render of seed 44 (the floor). 7 clips.
- Job count: 2 device jobs planned, 3 at most (the third only as the resume of a job that
  was preempted or ran out of its 570 s), each 600 s at most, preemptable, one model load
  per job. About 20 box-minutes planned, 30 at most.
- Box: blx04, through its broker, all clips there (both clips of every pair on the same box).
- Tree: ltx-rt e1004b93bcb6 (the commit that added the gain), on the t1140-land build.
- Driver: task 1482's driver at 4091f610860c with task 1487's two edits (arms 2o and po).

Erratum to line 1 (10:53 EST, still before any clip of this task exists): its last
sentence has the words the wrong way round. Meant, and used: line 1 holds when the key-on
clip is worse than its twin (swim_mean higher, or static_frac lower) by no more than the two
key-off renders of seed 44 differ from each other on the same number; it misses when the
gap in the worse direction is larger than that floor.

## Staging and jobs (about 10:54 EST 12-08, before any clip exists)

- Data folder on blx04: `/home/smarton/fasth3/data/t1519` (ledger entry #8213; `rm -rf` it and close the entry when
  the reads are done). Staged by `prep1519.sh` (through fasth3-cpu): the tree of e1004b93bcb6 (P0C.sha), reflink
  copies of task 1482's caches, the ex2 start picture, `job/drive_t1519p.py` (task 1482's driver at 4091f610860c with
  task 1487's two edits: arms 2o and po) and `job/run1519p.sh`.
- Checks passed on CPU: `armenv1519.py` on both plans (arm po = arm 2p + MINIMAX_H3_CHROMA_PICTURE_REF=0, same seed,
  same start picture, 9 clips, seeds 42, 43, 44); `run1519p.sh v1tp check <plan> -` on both plans ("T1519 check ok",
  build e73131f2687c, file /home/sulphur/models/v1/v1t.safetensors, the as-served load switches); device-lint rc 0.
- Jobs (2 planned, 3 at most, each 600 s at most, preemptable, one model load each):
  - j1 (`spec-j1.txt`), seed 44: key off (first clip after the load, token -w), key on, key off, key off again (-w2).
    Floor = the key-off clip against the key-off clip rendered again (`po-s44` against `po-s44-w2`); the first clip
    after the load is a third key-off render, read beside them and named as the first clip after a load.
  - j2 (`spec-j2.txt`), seeds 42 and 43: key on (first clip after the load, -w), then key on and key off of 42, key
    on and key off of 43. The pairs use the clips without -w.
  - a third job only as the resume of the one that ended with exit 7 (same spec: kept clips are skipped).
- Box: blx04. At about 10:52 EST its broker held sulphur's serving job and two FastH3 jobs queued (154, 155);
  yyz2-d35u08's line was empty, but what is staged there (task 1452) is another driver on another tree commit with
  cold caches for this recipe, so the first job there would be a set-up job, and this task has 3 jobs in all.
  Everything this job needs is warm on blx04, and both clips of every pair come from the same box.
- Chain: `ttp detach chain1519 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1519/chain1519.sh`;
  it writes `chain1519.results` (one line per job), `chain1519.state` and, at its end, `chain1519.done`.
- Clips land in `/home/smarton/fasth3/data/t1519/out/v1tp/` (`<name>.json` record with chroma_log, lossless frames).

## Launch (10:55 EST 12-08) and state at 10:58 EST

- Correction of times: this section's header and the box line first said 11:10 and 11:05 EST; both were
  mis-read clocks. The commits are the record: pass lines ff1f652230ae at 10:47 EST (15:47 UTC), erratum,
  staging and specs b697999916ec at 10:55 EST. The pass-lines header says 10:50 EST; its commit is 10:47 EST.
  No clip of this task existed at either commit (the first job was submitted after both).
- Chain launched 10:55 EST: `ttp detach chain1519 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1519/chain1519.sh`
  (run 5680). Its own log: tt-project/t1519/chain1519.log; one line per finished job in
  tt-project/t1519/chain1519.results; job ids in chain1519.state; chain1519.done holds the worst rc at its end.
- Job 1 of at most 3: blx04 broker job 156 (spec-j1.txt), submitted 10:55:33 EST, queued behind FastH3's
  own 154 (t1510, running) and 155 (t1489). Job 2 (spec-j2.txt) is submitted by the chain after job 156 ends.
- Wait check: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/5680/chain1519.rc`.
- Next step after the chain ends: read chain1519.results (a job exit other than 0 or 7: quote the last 20
  lines and the first error line of /home/smarton/fasth3/data/t1519/out/v1tp/run.last.log), check each
  record's chroma_log (gain used or not, g_0), then `bash tt-project/t1519/read1519.sh` (measures), then the
  eye pass on the pairs and difference videos, then the verdict line here.

## Job 1 done (11:10 EST 12-08)

- blx04 broker job 156 (spec-j1.txt): completed, exit 0, 10:55:33 to 11:10 EST with the queue wait. Four clips of
  seed 44 in /home/smarton/fasth3/data/t1519/out/v1tp/: 2p-s44 (key on), po-s44 (key off), po-s44-w (key off,
  first after load), po-s44-w2 (key off again: the floor render).
- All four records carry 'chroma ramp trim: gain 0.9954 at frame 8 is outside 0.93 to 0.99; ramp kept': the first
  trim (15bb9b9ec960) does nothing on this clip, so the pair differs only by the picture-referenced gain.
- Job 2 of at most 3: broker job 161 (spec-j2.txt), submitted 11:10:32 EST, behind 158 (t1488), 159 (sulphur) and 160 (t1489).
- Measures script: tt-project/t1519/read1519.sh (+ read1519.py), commit 845da3075b3c; outputs under
  /home/smarton/fasth3/private/erosmax-colour/t1519/ (clips/, records.txt, bgstab-one.jsonl, bgstab-pairs.jsonl,
  pairs/, crops/, score.list, ROWS.md, rows.json). Dry-run folders /home/smarton/fasth3/data/t1519/dryrun-in and
  dryrun-out hold no result (made from task 1494's ErosMax v1t mp4s to test the script).
- 11:16 EST: `bash tt-project/t1519/read1519.sh all` started detached on the four seed-44 clips (run 5680,
  read1519a). After job 2: run it again (it skips what exists), then score.list through fasth3-score, then `table`.

## Seed 44 read (11:20 EST 12-08)

Rows: `/home/smarton/fasth3/private/erosmax-colour/t1519/ROWS.md` (X below is that folder), written 11:18 EST by
`read1519.sh all` (detached as read1519a, rc 0). VBench on the four seed-44 clips is scoring on yyz2-d26u02
(detached as score1519a, logs `X/vb/<token>.log`); it is not in the table yet.

- Picture gain: key on USED 0.9727; the key-off clips say "OFF, would be 0.9727". Ramp trim kept on all four.
- Floor: po-s44 against po-s44-w2 (and against po-s44-w) is byte-equal on the device frames, so the floor is 0
  on every measure (ratio_own 1.0000).
- Bytes, po-s44 against 2p-s44: 0 luma bytes differ; 57232729 of 376233984 chroma bytes differ.
- `gaincheck1519.py` (fasth3-cpu): seed 44, 243 frames, luma_bytes_differ 0, gain median 0.97272 (min 0.97269,
  max 0.97275), at most 1 code off the one-gain prediction, 0 chroma bytes over 1 code. The key-on clip is the
  key-off clip with U and V times 0.9727 in every frame, nothing else.
- Row pan-s44 (key off / key on): swim_mean 0.4455 / 0.4685 (+0.0230); swim_p95 1.8006 / 1.8504 (+0.0498);
  static_frac 0.633 / 0.632 (-0.001); cam_px 1.112 / 1.112; ratio_own 1.0520.
  Chroma over the start picture (export): f0 1.0251 / 0.9973, f8 1.0303 / 1.0016, f24 1.0026 / 0.9750,
  f120 1.0373 / 1.0091. Still-pixel flicker whole frame 1.9694 / 1.9692 (left 1.8510 / 1.8500, centre
  3.2988 / 3.2990, right 1.6453 / 1.6435).
- By the letter of pass line 1 seed 44 misses: swim_mean is higher by 0.0230 and static_frac lower by 0.001
  against a floor of 0. The pass lines stay as written. Beside the miss goes what the bytes say: luma is
  byte-identical and chroma has one constant gain, so the gain cannot move or pulse the background. The
  stability tool reads grey made from the BGR of a lossy mp4, where chroma leaks in; `lumactl1519.sh` is the
  control for that (the same tool on each export's luma plane alone).
- Eye, frame 120 of `X/pairs/pan-s44.mp4`: layout and labels right; key off and key on look the same, and
  the two frame-difference panels look the same. Frames 8 and 236 (`X/look/pan-s44-1.png`, `-3.png`) not looked at yet.

State: job 2 (broker job 161: 2p-s42-w, 2p-s42, po-s42, 2p-s43, po-s43) queued since 11:10:32 EST behind jobs
158, 159 and 160. `post1519.sh` runs detached as post1519: it waits for `chain1519.done`, then `read1519.sh all`,
`fasth3-score --list X/score.list` and `read1519.sh table`. Log and rc: `tt-project/state/runs/5680/post1519.log`, `.rc`.

Next step, once post1519.rc exists: read post1519.log and chain1519.results (a job exit other than 0 or 7:
quote the last 20 lines and the first error line of `/home/smarton/fasth3/data/t1519/out/v1tp/run.last.log`);
scoring exit 75: wait on `tt-project/harness/bin/fasth3-score-bean up`, rerun the score list, then
`read1519.sh table`; run `gaincheck1519.py` and `lumactl1519.sh 42 43 44`; read `X/ROWS.md`; look at
`X/pairs/pan-s42.mp4`, `pan-s43.mp4`, `pan-s44.mp4`, the `diff-s<seed>.mp4` videos and `X/crops/`; write the
verdict line here; remove `/home/smarton/fasth3/data/t1519` and close ledger entry 8213; result.json.

## Luma control, seed 44 (11:22 EST 12-08)

`lumactl1519.sh 44` (detached as lumactl1519a, rc 0; rows in `X/control/bgstab-luma.jsonl`): the same stability
tool on each export's luma plane alone (chroma set to 128, lossless).
- key off: swim_mean 0.4844, swim_p95 1.8691, static_frac 0.621, cam_px 1.113
- key on:  swim_mean 0.4782, swim_p95 1.8879, static_frac 0.633, cam_px 1.115
On luma alone the gap turns round (key on lower swim_mean by 0.0062, higher static_frac by 0.012). The device
luma of the two clips is byte-identical, so what is left here is the lossy export alone. The +0.0230 of the
table's rows is therefore of the size the tool moves by with no change in the picture's motion at all.
Eye, seed 44: frame 8 of the pair (both sides and both frame-difference panels look the same) and frame 120 of
`X/pairs/diff-s44.mp4` (a faint, flat difference on coloured surfaces only: lamps, skin, the can; no edges, no
moving structure).
At 11:21 EST job 161 was running. result.json of run 5680 is a `waiting` hand-off on post1519.rc.

## Run 5738: job 2 done, all rows, controls, eye pass (12:20 to 12:35 EST 12-08)

Job 2 (broker job 161) ended exit 0 at 11:24 EST; `post1519` rc 0. 2 device jobs used of at most 3; no more renders.
`read1519.sh table` rerun at 12:24 EST (the seed-44 scoring ended just after the first table): `X/ROWS.md` is whole.

Rows, key off / key on (on - off), pan request ex2, 10 s 1344x768, 243 frames:

| seed | picture gain | swim_mean | static_frac | ratio_own | VBench background | subject | imaging | flicker |
|---|---|---|---|---|---|---|---|---|
| 44 | 0.9727 | 0.4455 / 0.4685 (+0.0230) | 0.633 / 0.632 (-0.001) | 1.052 | 0.9173 / 0.9201 (+0.0028) | +0.0004 | +0.0008 | -0.0002 |
| 42 | 0.9739 | 0.3514 / 0.3349 (-0.0165) | 0.644 / 0.636 (-0.008) | 0.953 | 0.9211 / 0.9247 (+0.0036) | -0.0008 | 0.0000 | -0.0004 |
| 43 | 0.9726 | 0.3893 / 0.3849 (-0.0044) | 0.661 / 0.657 (-0.004) | 0.989 | 0.9348 / 0.9325 (-0.0023) | -0.0001 | +0.0002 | -0.0003 |
| floor, seed 44, two key-off renders | - | 0.0000 | 0.000 | 1.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

Chroma magnitude against the start picture, key off / key on: frame 0 1.025 / 0.997 (s44), 1.024 / 0.997 (s42),
1.025 / 0.997 (s43); frame 8 1.030 / 1.002, 1.008 / 0.982, 1.008 / 0.981; frame 24 1.003 / 0.975, 0.977 / 0.951,
1.001 / 0.974; frame 120 1.037 / 1.009, 1.040 / 1.012, 1.034 / 1.006. `2p-s42-w` (first clip after the load)
reads the same as `2p-s42` on every row. The ramp trim (15bb9b9ec960) did nothing on these clips.

Gain check, all three seeds (`gaincheck1519.py`, detached as gain1519b, rc 0): luma bytes that differ 0;
gain median 0.97387 (s42), 0.97256 (s43), 0.97272 (s44), min and max within 0.00004; no chroma byte more than
1 code off the one-gain prediction. Key on is key off with U and V times one constant, nothing else.

Controls for line 1, the same tool on three readings of the same frames (`X/CONTROLS.md`), swim_mean gap /
static_frac gap:
- seed 44: export +0.0230 / -0.001; luma of the export alone -0.0062 / +0.012; device frames wrapped lossless
  (`lossctl1519.sh`, detached as lossctl1519, rc 0) -0.0274 / +0.008
- seed 42: export -0.0165 / -0.008; luma alone +0.0023 / +0.005; lossless -0.0002 / 0.000
- seed 43: export -0.0044 / -0.004; luma alone -0.0111 / 0.000; lossless +0.0022 / -0.001
The gap changes sign with the reading on every seed, on luma that is the same byte for byte. The tool itself
moves by up to about 0.03 swim_mean and 0.012 static_frac from the export and from chroma read as grey. The
floor of 0 (byte-equal renders) did not capture that.

Eye pass (frames cut to `X/look/` with `/tmp/look1519.sh`): pairs of seeds 42, 43, 44 at frames 8, 120, 236:
both colour panels show the same picture, key on a shade less saturated; the two frame-difference panels look
the same; labels and layout right. `diff-s42` at 120 and 236, `diff-s43` at 8 and 120, `diff-s44` at 120: a
faint, flat difference on coloured surfaces only (lamps, sea, sand, skin), no edges, no moving structure.
Crops `pan-s42-f8.png`, `pan-s43-f120.png`: the same sky, roof and trees on both sides. No swim, pulse or
colour step in key on that key off does not have.

## Verdict

PAN: misses line 1 (background stability against the floor, by the letter: the floor came out 0, key on reads
swim_mean +0.0230 on seed 44 and static_frac lower by 0.001, 0.008 and 0.004 on seeds 44, 42 and 43). Lines 2
(VBench background +0.0028, +0.0036, -0.0023, limit -0.005) and 3 (eye) hold on all three seeds.

What the miss is: the measure, not the picture. Luma is byte-identical, the chroma change is one constant
gain of 0.973, and the stability gap changes sign with how the same frames are read (seed 44: +0.0230 on the
export, -0.0274 on the lossless frames). The gain does not make the pan background worse. Task 1487's -0.0098
VBench background on its seed-44 pan clip is not reproduced on device renders of the landed head (+0.0028).

Smallest change named for the miss, not built: none in ltx-rt. One commit to `tt-project/t990/bgstab.py`, an
option that reads the Y plane of lossless frames instead of grey made from a lossy export's BGR; a revert
undoes it. On that reading key on and key off are the same input, so line 1's gap is 0. If the gain is to go
anyway: the default of `MINIMAX_H3_CHROMA_PICTURE_REF` off in `models/tt_dit/pipelines/minimax_h3/policy.py`,
one line, which gives back frame 0 at 1.025 of the start picture's chroma; not my pick.

Clean-up: `/home/smarton/fasth3/data/t1519` removed, ledger entry 8213 closed. The six pair clips' device
frames stay lossless in `X/control/*-lossless.mp4`.
