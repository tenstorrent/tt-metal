# Addendum 17:48 PST 12-07 (run 5376): read this first, it is the newest

Order in force: the update of 17:25 PST (yyz2-c28u02 asked back as a serving box; off it by 18:00 PST; start nothing
new on yyz2-c28u02, yyz2-c28u08 or yyz2-b20u20; the d30u08 clean-up waits for Quad's row, soak ends about 04:00 PST 12-08).

Done in this run:
- The 124-frame tracking-shot reference on yyz2-c28u02 had ended by itself at 17:24 PST (6 forwards, 194.5 min, rc 0).
  Chain gotrack-yyz2-c28u02 (run 5303) fetched the 124 frames, wrote the rows, posted `ROWS flash-cpu hitch`, then fetched
  forward00-05.pt and final-latents.pt (sha256 equal on both sides) and ended with rc 0 at 17:40 PST.
- Read posted as `ROWS flash-cpu hitch read`: frame step over the clip's median at frames 60 / 84 / 108: reference
  1.63 / 1.40 / 1.45, device (arm A, 124 frames) 1.49 / 1.44 / 1.40; at 52 / 76: 1.10 / 0.95 against 1.08 / 0.95. The
  authors' code in float32 steps at the same frames as the device clip: the hitch is the model's own on this shape.
  Rows /home/smarton/fasth3/data/t1446/post-yyz2-c28u02-s44-124f-track/rows.txt, sheet look/hitch-59-61.png there.
  `hitch-44-124f-track` is in pieces.seen. Not known: which part (transformer or VAE decode) makes the step; no CPU
  reference of the 243-frame shape (device steps at 52 and 76 there).
- yyz2-c28u02: /mnt/raid/smarton/fasth3-ref1446 removed at 17:41 PST by its literal path (no process of ours, no serving
  worker seen), entry 7956 closed, one note each to Quad (d0429744c0e52821), tt-buddy (d69480f050ed0445) and sulphur
  (036fd8dfc67dcf3b), queued behind the hourly limit. Nothing of ours is on that box.
- `ttp obligation progress o569` filed (17:45 PST).

Left (one mechanical step, light wake):
1. yyz2-d30u08: our idle folder /home/smarton/fasth3-ref1446 (entry 7905). Probe `tt-project/t1446/probe-d30u08.sh`
   passes once Quad's row for d30u08 is free (or at 08:00 PST 12-08); then run `tt-project/t1446/clean-d30u08.sh`
   (re-checks the row, removes the folder at nice 19, closes 7905, tells Quad, writes
   /home/smarton/fasth3/data/t1446/clean-d30u08.done; exit 3 with the reason if it could not).
2. Then `ttp obligation receipt o569 "<evidence>"` and the `done` hand-off.
Unscored, no row waits for it: motion smoothness VBench of seeds 44 and 43 (exabox job 262746 was pending); never
rerun `fasth3-score --list` on vb/list.run2.txt while that job is pending.

# Addendum 16:12 PST 12-07 (run 5351): read this first, it is the newest

Orders in force: the updates of 14:25, 14:40, 14:46 and 15:22 PST (hand-off line $85; one step per run).

Done in this run (woken by key `twinO-s42`, now in pieces.seen):
- `ROWS flash-cpu s42 arm O` posted (2 parts). Table: /home/smarton/fasth3/data/t1446/split/rows-s42-armO.txt; JSON
  split/bgshift-s42-O.json and split/bgshift-s44-O.json (ref, A, S, O each). O = land head 10155687b2b4 with the speed
  defaults off (hifi4 matmuls, AGMM accurate, AdaLN precompute, prompt reuse and step cache off), blx04 job 691,
  frames /home/smarton/fasth3/data/t1445/out/flasho3/frames/flashO-ex4s-n107-f6-a-s<seed>.yuv; start noise equal.
  Seed 42: O sways like A (both windows together, largest 6.64 / 6.27 px, 0.28 px a frame, no zoom: windows within
  0.1 px in x); flicker text / leaves 1.973 / 1.237 (3.00x / 2.64x of ref), shift out 0.838 / 0.704 (1.28x / 1.50x).
  So the camera motion on seed 42 is on every device arm (A, O, S) and not in the float32 CPU reference; the speed
  defaults only change which motion (S: zoom). The miss is not caused by the port's speed defaults.
  Seed 44: A, O, S all equal the reference (under 0.07 px).
- Not known, no run of this task settles it: why the device moves on seed 42 (bf16 on the device against float32 on
  CPU, or a fault both trees share); whether one arm rendered twice from the same noise moves the same way.

Still open, one step per run:
1. Tracking rows (chain gotrack-yyz2-c28u02 posts `ROWS flash-cpu hitch`; about 17:05 PST): read
   /home/smarton/fasth3/data/t1446/post-yyz2-c28u02-s44-124f-track/rows.txt, frames 60, 84, 108 with 52, 76 beside;
   `echo hitch-44-124f-track >> /home/smarton/fasth3/data/t1446/pieces.seen`.
2. Clean-up on yyz2-c28u02 (entry 7956) and yyz2-d30u08 (entry 7905), one note to Quad; then `ttp obligation receipt o569`.

# Addendum 15:38 PST 12-07 (run 5338): read this first, it is the newest

Orders in force: the updates of 14:25, 14:40, 14:46 PST and of 15:27 PST (hand-off line lifted from $64 to $85; one step per run).

Done in this run (woken by key `twinS-s42`, now in pieces.seen):
- `ROWS flash-cpu s42 arm S` posted. Table: /home/smarton/fasth3/data/t1446/split/rows-s42-armS.txt; JSON
  split/bgshift-s42-S.json (ref, A, S) and split/bgshift-s44-S.json (ref, S). S = the port as served, land head
  10155687b2b4, blx04 job 681, lossless frames /home/smarton/fasth3/data/t1445/out/flashs3/frames/flashS-ex4s-n107-f6-a-s<seed>.yuv;
  start noise equal (video sha256 983304346682b242).
  Seed 42: S does not sway; its windows move apart in x (text +5.83 px, leaves -6.48 px at frame 106: 12.3 px over
  1150 px, about 1.1 %, 0.10-0.12 px a frame), a slow zoom. Flicker text / leaves: ref 0.657 / 0.469, A 1.931 / 1.220,
  S 1.120 / 0.702; shift out: S 0.723 / 0.585 (1.10x / 1.25x of ref), A 0.812 / 0.693 (1.24x / 1.48x).
  Seed 44: S equals the reference (0.06 px; 0.667 / 0.472 against 0.665 / 0.466).
- Step 4 (left-over 1.24x / 1.48x): a turn or zoom term is ruled out by arithmetic on the tracks (largest per-frame
  difference between the two windows' shifts 0.29 px A, 0.41 px S over 1150 px: under 0.035 px a frame at a window's
  edge). Cause: not known. Do not spend more on it.

Still open, one step per run:
1. Tracking rows (chain gotrack-yyz2-c28u02 posts `ROWS flash-cpu hitch`; about 17:05 PST): read
   /home/smarton/fasth3/data/t1446/post-yyz2-c28u02-s44-124f-track/rows.txt, frames 60, 84, 108 with 52, 76 beside;
   `echo hitch-44-124f-track >> /home/smarton/fasth3/data/t1446/pieces.seen`.
2. Arm O's 4 s twin on seed 42 (key `twinO-s42`): same call as above with `O=<its yuv>` added, out split/bgshift-s42-O.json;
   say whether the zoom is there with the speed defaults off; `echo twinO-s42 >> pieces.seen`.
3. Clean-up on yyz2-c28u02 (entry 7956) and yyz2-d30u08 (entry 7905), one note to Quad; then `ttp obligation receipt o569`.

# Addendum 15:00 PST 12-07 (run 5334): read this first, it is the newest

Orders in force: coordinator updates of 14:25, 14:40 and 14:46 PST (order o591: no VBench scoring starts on blx04).

Done in this run:
- VBench on blx04 (o591): the list had been put on blx04 by `pairs1446.sh` calling `fasth3-score --list
  /home/smarton/fasth3/data/t1446/vb/list.run2.txt` (exabox job 262746 PENDING since 14:24 PST, so the driver scored on
  blx04's places). Stopped at 14:52 PST with `ttp detach --stop-pids` (pids 142990, 3241262, 3241402 only); the running
  clip (pid 755293) ended by itself. pairs1446 is over (rc 143, key `fail-pairs1446` in pieces.seen); all three pairs
  were done before. NEVER rerun `fasth3-score --list` on that list while job 262746 is PENDING: it scores on blx04 again.
  Left unscored: motion smoothness of ref and device for seeds 44 and 43 (4 rows); fetch only after job 262746 ended or
  through the Beanfield route once task 1461 posts `ROWS scoring route beanfield`. No row waits for them.
- Posted: the o591 note, `ROWS flash-cpu hitch half` (no rows: the half-size run was ended at 14:35 PST after 1 of 6
  forwards, before the update said to let it end; nothing restarts on yyz2-b20u20), `VB flash-cpu 4 s` (8 lines).
- probe1446.sh: wakes also on task 1445's 4 s twins of arms S and O on seed 42
  (`/home/smarton/fasth3/data/t1445/out/*/flash[SO]-ex4s-n107-*-s42.mp4`, keys `twinS-s42`, `twinO-s42`) and at
  18:30 PST 12-07 if the tracking rows are not there (key `late-track`).

State at 14:54 PST: full-size 124-frame tracking reference on yyz2-c28u02 alive (remote pid 2364172, nice 19, 62 GB),
forward 2 of 6 at block 36 of 50, 25.9 min a forward, end about 17:05 PST; guard alive (hard mode: a new process over
6 GB or holding a chip file in two looks ends the render, forwards kept); no serving worker, no chip-file holder.
Chain `gotrack-yyz2-c28u02` (run 5303) watches it and posts `ROWS flash-cpu hitch` through hitch1446.sh.
Quad's file: c28u02 free, Quad holds its own runs off it; d30u08 busy with Quad #15286 run.sh since 14:52 PST
(do not touch it: the home folder clean-up there, change entry 7905, waits for a free row).

Next step for the waking run (one step per run):
1. Tracking rows: `head -c 3000 /home/smarton/fasth3/data/t1446/post-yyz2-c28u02-s44-124f-track/rows.txt`; look at the
   stack frames around 60, 84, 108 (52 and 76 beside); post the read; `echo hitch-44-124f-track >> pieces.seen`.
2. Clean-up: /mnt/raid/smarton/fasth3-ref1446 on yyz2-c28u02 once the frames are on blx04 (hashes), close 7956; the
   d30u08 home folder (nice 19, ionice -c 3) when Quad's row is free, close 7905; one note to Quad.
3. Seed 42 twins of arms S and O (task 1445) when the probe names them: bgshift1446.py and the flicker rows beside the
   reference (`split/bgshift-s42.json` is the A row to set them beside).
4. Left-over 1.24x / 1.48x of seed 42: `not known` unless one cheap CPU read fits (a turn or zoom term in the fit).
5. Then `ttp obligation receipt o569`.
Money: the spec says hand off by $64; the task stood at about $61 when this run ended.

# Addendum 14:50 PST 12-07 (run 5325)

Posted in this run: `ROWS flash-cpu s43` (1/2, 2/2, luma), `ROWS flash-cpu 3seeds` (2 parts), `ROWS flash-cpu s42 split`
(3 parts, 14:46 PST). All seven cells are done. Orders in force: coordinator updates of 14:26 PST and 14:39 PST.

Seed 42 split (the miss stands as written; no line of RULE-cpu.txt is rewritten; no verdict from one seed):
- Export ruled out: lossless frames give the same flicker gap (text 0.600 ref / 1.688 A, leaves 0.484 / 1.173).
- Start noise equal on all three seeds (sha256 of the reference's record = the twin's record, task 1445 flasha2/noise).
- The device clip's still background moves as a whole on seed 42 (up to 5.25 px, 0.27 px a frame; reference 0.05 px;
  seeds 44 and 43 under 0.08 px both sides). With the shift out, A's flicker is 1.24x (text) and 1.48x (leaves) of the
  reference: that rest is not explained. Script bgshift1446.py (numpy phase correlation; the venv has no cv2, so
  bgstab.py fails), outputs /home/smarton/fasth3/data/t1446/split/bgshift-s{42,44,43}.json. Run it as
  `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I tt-project/t1446/bgshift1446.py OUT.json REF_FRAMES_DIR name=CLIP.yuv`.
- Task 1445 at 10 s (arm A, first+last pictures): text / leaves 0.162 / 0.142 (s42), 0.158 / 0.166 (s43), 0.164 / 0.175 (s44).
  4 s twins of arms O and S do not exist; the ask is posted (`ask for task #1445`, 14:48 PST) and is a follow-up.

Boxes at 14:50 PST:
- yyz2-b20u20: nothing of ours. The paused half-size run (44-124f-trackhalf, 1 of 6 forwards) was ended at 14:35 PST
  under the 14:26 order and the raid folder removed; entries 7919 and 7972 closed; Quad told (note 0b72ef6d8b5b276b).
  The 14:39 update ("let it end") came after that: no restart, so there is no `ROWS flash-cpu hitch half` (said in a
  note at 14:45 PST). Chains gotrack-yyz2-b20u20 (run 5303) and resume-yyz2-b20u20 (run 5325) were stopped with
  `ttp detach --stop`; key end-gotrack-yyz2-b20u20 is in pieces.seen.
- yyz2-c28u02: home folder removed, entry 7906 closed. The full-size tracking render (44-124f-track, 124 frames
  1344x768, seed 44, 6 forwards) runs from /mnt/raid/smarton/fasth3-ref1446 (entry 7956 open), pid 2364172, set to
  nice 19 at 14:38 PST (it had started at nice 0), CPUs 4-31. Forward 1: 25.9 min (ended 14:35 PST); end about
  17:05 PST. Chain gotrack-yyz2-c28u02 (run folder 5303) fetches it and runs hitch1446.sh, which posts
  `ROWS flash-cpu hitch` and touches /home/smarton/fasth3/data/t1446/post-yyz2-c28u02-s44-124f-track/DONE.
- yyz2-d30u08: only our idle home folder /home/smarton/fasth3-ref1446 (entry 7905 open; seed 44's copies on blx04
  have equal sha256, 107 frames). Not removed: the box had load 44 at 14:38 PST (not ours) and did not answer ssh
  within 60 s at 14:41 PST. Remove it (nice 19, ionice -c 3) when it answers and Quad's row is free, then close 7905.

hitch1446.py now reads frames 52, 60, 76, 84, 108 (commit f71f153d13a4). On task 1445's 124-frame device clip
(flasha4/flashA-mos-n124-f6-t-s44.mp4) it gives 1.51 1.46 1.42 at 60, 84, 108 and 1.09, 0.96 at 52, 76
(task 1445: 1.50 1.44 1.38; limit 1.61).

VBench (pairs1446's list, /home/smarton/fasth3/data/t1446/vb/list.txt, 12 rows): 5 rows scored at 14:40 PST. Post the
`VB` lines (`grep -h '^VB' /home/smarton/fasth3/data/t1446/vb/*.log`) when all 12 are there.

Next step for the waking run:
1. `bash tt-project/t1446/probe1446.sh`; `head -c 3000 /home/smarton/fasth3/data/t1446/post-yyz2-c28u02-s44-124f-track/rows.txt`;
   look at stack-ref*.mp4 frames around 60, 84, 108. Say whether the authors' code jumps there (device: 1.51 1.46 1.42)
   and not at 52 and 76. Post the read (the chain posts the rows themselves).
2. Remove /mnt/raid/smarton/fasth3-ref1446 on yyz2-c28u02 once the frames are on blx04 (hashes), close 7956; the
   d30u08 home folder as above, close 7905; one note to Quad. Add hitch-44-124f-track to pieces.seen.
3. VBench lines; 4 s twins of O and S when task 1445 has them; then `ttp obligation receipt o569`.

# Addendum 14:10 PST 12-07 (run 5303): read this before the section below

- Seed 42 is read and posted: notes `ROWS flash-cpu luma s42` and `ROWS flash-cpu s42` (1/2, 2/2). Against arm A
  (task 1445's device clip of the author's branch): P1 PASS (1.02x/0.99x/0.96x), P2 MISS (FF 1.85x, ST 18.8x,
  LV 11.7x; the difference video shows still edges and sign text shimmering on the device clip only), P3 PASS,
  first pass 23.1 dB / PCC 0.902. Keys pair-s42 and ref-s42 are in /home/smarton/fasth3/data/t1446/pieces.seen.
- How a seed is read in three cheap calls: `head -c 9000 $D/read-s<seed>.txt` (pairs1446 writes it: rows, pass
  lines, first pass, sheets); Read `$D/look-s<seed>/crops-sheet-s<seed>.png`, `stack-ref-s<seed>.png`,
  `stack-hfa-s<seed>.png`; post `ROWS flash-cpu s<seed>` in two notes under 1,100 characters; add `pair-s<seed>`
  and `ref-s<seed>` to pieces.seen. The luma rows are in `$D/post-<alias>-s<seed>/dark.txt` (ref and twin).
- Seed 44: 107 frames on blx04 at 14:06 PST (ref-yyz2-d30u08-s44); its post step and pair read were running.
  Seed 43 (yyz2-b20u20): 5 of 6 forwards at 13:34 PST.
- Tracking shot, full size: `bean-s44-124f-track` launched on yyz2-c28u02 at 14:07 PST (raid folder; Quad told;
  change entry added by gotrack1446.sh). Half size: gotrack-yyz2-b20u20 waits for seed 43's clip on blx04.
- Left: ROWS s44, s43, luma rows of 44 and 43 beside the twins, the three-seed lines (mean over seeds, hardware,
  what is not known), VBench lines if scored, the hitch read, box folders and change entries 7905, 7906, 7919 and
  the tracking entries (a folder stays while a render runs in it), `ttp obligation receipt o569`.
- Budget: the task had about 59.5 of 70 dollars spent at this hand-off; the 64-dollar line leaves about 4.5.

# task 1446 notes

## State at 14:05 PST 12-07 (run 5303): read this first
D=/home/smarton/fasth3/data/t1446, E=tt-project/t1446.
- 4 s hedgehog references (107 frames, 6 forwards): seed 44 on yyz2-d30u08 (/home/smarton/fasth3-ref1446, change 7905),
  seed 42 on yyz2-c28u02 (/home/smarton/fasth3-ref1446, change 7906; done on the box at 13:52 PST), seed 43 on yyz2-b20u20
  (/mnt/raid/smarton/fasth3-ref1446, change 7919). Watchers (run folder 5267: beanw-s44, beanw-s42, go43) fetch the frames
  into $D/ref-<alias>-s<seed>, run post1446.sh into $D/post-<alias>-s<seed> (reference clip, dark.txt, pair inputs) and
  post `ROWS flash-cpu box free <alias>` (marker $D/boxfree-<alias>.posted).
- Left for them: looks first, then `ROWS flash-cpu s<seed>` by RULE-cpu.txt, `ROWS flash-cpu luma` (from each
  post-*/dark.txt: mean Y at frames 0, 8, 24 and frame 0 against the start picture, the reference beside the device
  twins), then the three-seed lines. Then remove the box folders and close 7905, 7906, 7919 (c28u02's home folder only
  after seed 42's forward files are on blx04; a raid folder stays while a tracking render runs in it).
- Tracking-shot references (coordinator updates of 13:00 and 13:25 PST): `bean/gotrack1446.sh <alias>` runs detached for
  yyz2-c28u02 and yyz2-b20u20 (run folder 5303: gotrack-<alias>.log and .rc; own logs $D/gotrack-<alias>.log). The first
  box whose 4 s clip is safe on blx04 takes tag 44-124f-track (1344x768), the other 44-124f-trackhalf (672x384, early
  read, not like for like). Each reads both status files (boxok1446.py), tells Quad, adds the change entry, stages
  (bean/stagetrack1446.sh), starts bean-s<tag> under /mnt/raid/smarton/fasth3-ref1446 and becomes the watcher
  (watch1446.sh with POST=hitch1446.sh): RATE notes `flash-cpu 124f track[ half]`; at the end hitch1446.sh posts
  `ROWS flash-cpu hitch`, deletes the box's lossless frames, tells Quad and touches $D/post-<alias>-s<tag>/DONE.
- Start noise of 44-124f-track equals task 1445's twin record (video 1a393a2a2460ebc4, audio e2faa70494a35866):
  $D/noise-s44-124f-track.cmp. Text-only request: prompt $D/in/mo-prompt.txt (sha256 30290e69f342cc43...).
- hitch1446.py on task 1445's 243-frame device clip (its mp4): frame step over the median 1.32 at frame 28, 1.95 at 52,
  1.88 at 76, 1.55 at 100; neighbours 1.03-1.38; limit 1.61. The reference's rows go beside these.
- Left for the tracking references: read post-<alias>-s<tag>/rows.txt and stack-*.mp4, say whether the authors' code
  shows the hitch (frames 28, 52, 76, 100); then `ssh <alias> rm -rf /mnt/raid/smarton/fasth3-ref1446` once nothing of
  ours runs there, close the change entries, and add the handled keys to $D/pieces.seen (hitch-<tag>,
  end-gotrack-<alias>).
- Quad (note 371bd47f341ec75f): on its start note for the plain tray-test run on yyz2-d30u08, pause our render there if
  one still runs (stop signal to our own process group, continue after its end note); nothing new there until the end
  note; nothing long on yyz2-d35u02.
- Wait probe: `bash tt-project/t1446/probe1446.sh || exit 1`.

## Earlier state (12:35 PST 12-07)
# task 1446: HyperFlow Flash CPU reference at 4 s (notes at 12:35 PST 12-07)

Order: message id 3774 (obligation o569). No push: reference clips, rows and sheets only.

## State

Cells done: card-setup, staged, rate. Open: ref-s44, ref-s42, ref-s43, rows-3seeds.

Three renders of the authors' code (float32, host CPU, 28 threads on CPUs 4-31, 6 forwards, 107 frames, 1344x768),
each from the device twin's start noise (the run logs read `equal` for condition, video and audio):

| seed | box | folder on the box | remote job, pid | change entry | started | forwards kept at 12:32 PST |
| --- | --- | --- | --- | --- | --- | --- |
| 44 | yyz2-d30u08 | /home/smarton/fasth3-ref1446 | bean-s44, 139969 | 7905 | 11:12 PST | 3 of 6 |
| 42 | yyz2-c28u02 | /home/smarton/fasth3-ref1446 | bean-s42, 1642114 | 7906 | 11:12 PST | 3 of 6 |
| 43 | yyz2-b20u20 | /mnt/raid/smarton/fasth3-ref1446 | bean-s43, 1035577 | 7919 | 11:30 PST | 2 of 6 |

Measured rate: 1383 s a forward (23.05 min) on yyz2-d30u08 and yyz2-c28u02, 23.17 min on yyz2-b20u20.
Estimates: seeds 44 and 42 last forward about 13:30 PST, frames 13:45 PST, fetched and posted 13:55 PST;
seed 43 about 20 min later.

Seeds 44 and 42 sit on the root disk: they were placed before the 11:12 PST disk update and a running render is
not moved. Seed 43 is under the raid folder. Only fl2va_bf16 was fetched.

Quad was told before each start (notes a21f0f2c4e91e4a8, 4cf2a6743ab68da3). blx04 data: /home/smarton/fasth3/data/t1446
(change entry 7884).

## Model-free jobs on blx04 (run folder tt-project/state/runs/5267)

- `beanw-s44`, `beanw-s42`, `go43`: bean/watch1446.sh. Each polls its box every 4 min (state in
  /home/smarton/fasth3/data/t1446/bean-<box>-s<seed>.state, `seen=` is the forwards kept), fetches the render at its
  DONE and runs post1446.sh, which ends with /home/smarton/fasth3/data/t1446/post-<box>-s<seed>/DONE.
- `pairs1446`: pairs1446.sh, until 21:07 PST. Per seed: compares the twin's start-noise record of task 1445 with the
  reference's noise (noise-s<seed>.cmp), writes the reference's own read (read-s<seed>-ref.txt), and once task 1445's
  clip /home/smarton/fasth3/data/t1445/post/clips/flashA-ex4s-n107-f6-a-s<seed>-raw.mp4 is there, the pair's read
  (read-s<seed>.txt, pairs-s<seed>.done) and the VBench rows (vb/list.txt through fasth3-score).
- Wait probe: tt-project/t1446/probe1446.sh. The waking run lists what it handled, one key a line, in
  /home/smarton/fasth3/data/t1446/pieces.seen (keys in the probe's header).

## Next step for the waking run

1. `bash tt-project/t1446/probe1446.sh` names what is ready.
2. A fetched reference (post-<box>-s<seed>/DONE and ref-<box>-s<seed>/ with frames, record.json, run.log,
   progress.jsonl, final-latents.pt): check the fetch. The update of 12:10 PST: `ROWS flash-cpu box free <box>` goes
   out at once when the clip is safe on blx04. post1446.sh does that itself through boxfree1446.sh (marker
   /home/smarton/fasth3/data/t1446/boxfree-<box>.posted; its lines are in the watcher's log). A clip
   post-<box>-s<seed>/ref-s<seed>.mp4 with no marker: run `tt-project/t1446/boxfree1446.sh <ref dir> <clip>` or post
   the note by hand. The box folder is removed (the undo of its change entry, `ttp machines change close <id>`,
   a note to Quad that the box is free) only after the seed's clip AND its rows are safe on blx04.
3. Per seed, looks first: look-s<seed>/crops-sheet-s<seed>.png and stack-*.png, then the numbers in read-s<seed>.txt
   (or read-s<seed>-ref.txt while no twin exists), judged by RULE-cpu.txt (P1-P4). Post `ROWS flash-cpu s<seed>`.
4. After three pairs: the three-seed lines with hardware, seeds, frames, size and what is not known.
5. A noise-s<seed>.cmp that says DIFFERS: post it and render that seed again from the twin's noise.
6. Add the handled keys to pieces.seen; while a pair is still open hand off `waiting` on the probe again.

Task 1445 at 12:32 PST: no 4 s clip yet (its clips folder holds only 10 s clips, n243); its scripts name the 4 s
cases ex4s-n107-f6-a-s{44,42,43}, the names pairs1446.sh waits for.

Known gaps to state in the rows: aesthetic_quality is not scored (the project's tool has no model for it); the
reference's sound is read after the export's audio codec; arms S and O (the ltx-rt port) have no twins until task 1445
renders them.

Context row, task 1420 (8-step HyperFlow, seed 42, arm A twin against its CPU reference, export clips): luma PSNR
mean 29.19 dB, PCC 0.9716, lowest 22.11 dB at frame 79 (pass1446.py, /home/smarton/fasth3/data/t1446/pass/s42-8step.json).

## Run 5439 (20:19-20:40 PST 12-07): the d30u08 clean-up is folded into the wait

All seven cells are done and the answer is in the chat (run 5376). What is left is mechanical: remove our idle folder
/home/smarton/fasth3-ref1446 on yyz2-d30u08 (change entry 7905), close the entry, tell Quad.

- The old probe passed at 20:19 PST on Quad's row reading `free`, but that row was made while the box did not answer
  ssh (column 6: "no: box did not answer ssh (state unknown; read again next refresh)"): the bridge to every yyz2 box
  dropped about 20:19 PST (no listener on 127.0.0.1:2251), and Quad's 12 h soak on the box (Quad task 15263, unit
  tray-reliability.service, reliability.sh) is due to run until about 04:00 PST 12-08. Nothing was removed.
- probe-d30u08.sh now passes only when the forward has a listener, Quad's row is free and was made with the box
  answering, the box's lock is free, the box answers our ssh, and no tray soak runs on it (unit inactive, no
  reliability.sh process); or when the clean-up's marker exists; or after 12:00 PST 12-08 (a run then decides).
  Its not-yet reason is in /home/smarton/fasth3/data/t1446/probe-d30u08.state.
- clean-d30u08.sh has the same guards on its own side (it reads the box again before the rm) and refuses with exit 3.
- final-d30u08.sh is the wait's on_pass_cmd: it runs clean-d30u08.sh and, only on exit 0 with the marker
  clean-d30u08.done, writes the done hand-off to $TTP_RESULT from final-d30u08.json (the full chat answer with the
  box line filled in). Exit 3 wakes a run with the reason.
- Next step for a woken run: read probe-d30u08.state and the finalizer's output tail; if the box is reachable and
  Quad holds it for its next task (15302, from 04:05 PST 12-08), wait on the same probe again; never remove the
  folder while a soak or another Quad run is on the box.

## Run 5637 (06:26-06:35 PST 12-08, light wake): still waiting, Quad's run 15302 holds the box

- Woken by the coordinator's host-order update of 06:00 PST 12-08 (task 1495 waits for the host).
- Read at 06:27-06:29 PST: the bridge is back (listener on 127.0.0.1:2251), yyz2-d30u08 answers, our folder
  /home/smarton/fasth3-ref1446 is still there (not under /mnt/raid, where task 1495's 06:09 PST read looked),
  tray-reliability.service inactive, the box's lock free, Quad's row `busy | #15302 run.sh | until 06:27 PST`.
  probe-d30u08.sh: not yet ("Quad's row is not free"). Nothing was removed.
- Note posted: task 1446 has only clean-up left on the box, no render; task 1495 can take the host once Quad's row
  is free twice (its render and our rm at nice 19 on the root disk do not meet).
- Wait unchanged: retry_when probe-d30u08.sh, on_pass_cmd final-d30u08.sh (removes the folder, closes entry 7905,
  tells Quad, writes the done hand-off). After 12:00 PST 12-08 the probe passes and a run decides.
- 09:32 EST (06:32 PST): the home zone is now America/Toronto, so `final-d30u08.json` gives its times in EST and `final-d30u08.sh` stamps the box line and the done line in EST from the marker file (commit b3dd7c6af57a; the fill step was tested on a copy with a made-up done line, the clean script was not run). Probe read again: rc 1, Quad row still busy with run 15302. Same wait handed back.

## Run 5641 (09:35-09:45 EST 12-08): same wait, handed back in words the hand-off check takes

- The hand-off of run 5637 was refused by the harness: its `waiting_for` said the box "answers" and "Quad's row",
  which the check reads as a wait on another project's note. The wait is on a box state, not on a note: the
  `waiting_for` now says so without those words. No ack-wait probe applies (nothing was asked of Quad).
- Read at 09:35-09:40 EST: probe rc 1, Quad's row for the box `busy`, run 15302 between steps ("next job may start
  any time"). The box is held by Quad, so nothing was removed (device-work rule: stop while someone else holds it;
  the coordinator's line of 17:25 PST 12-07: the clean-up waits for Quad's row).
- probe-d30u08.sh: the fallback that passes the probe whatever the box says moved from 15:00 EST 12-08 to
  15:00 EST 12-09 (epoch 1796846400), so no model run is spent this afternoon on a box Quad still holds; change
  entry 7905 ends 13:57 EST 12-10. Its not-yet line no longer names the ended soak. Tested: rc 1 now, rc 0 with LATE=1.
- Wait: retry_when `tt-project/t1446/probe-d30u08.sh || exit 1`, on_pass_cmd
  `/home/smarton/fasth3/tt-metal/tt-project/t1446/final-d30u08.sh` (removes the folder, closes entry 7905, tells
  Quad, writes the done hand-off; exit 3 wakes a run with the reason in probe-d30u08.state).

## Run 5647 (09:49-10:00 EST 12-08): clean-up on yyz2-d30u08 done, task ended

- Woken on the probe's pass (Quad's row `free | no Quad run`, made 06:49 PST 12-08, box answering) and the
  coordinator's update of 06:42 PST (Quad's note 7f447c59ef46a861: its run on the box has ended).
- First run of final-d30u08.sh refused: clean-d30u08.sh's soak check matched its own remote shell (the remote
  command text held the words `runs reliability.sh`, which its own grep over /proc/*/cmdline finds). A read-only
  look showed no such process, unit tray-reliability.service inactive, our folder 38 G. Fixed by rewording that
  message (`runs the tray soak script`); the check itself is unchanged.
- Second run, 09:50 EST: /home/smarton/fasth3-ref1446 removed on yyz2-d30u08 (root disk 373 G free), change entry
  7905 closed, Quad told (note 18d8c331fe44bf7e), marker /home/smarton/fasth3/data/t1446/clean-d30u08.done.
  Checked after: the path is gone on the box, nothing named 1446 under /mnt/raid/smarton, entry 7905 not in the
  open list. Note posted so task 1495 can take the host.
- Hand-off: done, written by final-d30u08.sh from final-d30u08.json; the seed 42 follow-up is left out of it
  because the coordinator already queued it as its own task (follow-up 15577). Nothing left to do here.
