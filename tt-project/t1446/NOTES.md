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
