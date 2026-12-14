# Task 1873: LightX2V + reference sheet, arm s7: scene B with a still camera (one job), VBench rows of scene A

luma lines are read on raw clips; the serving host corrects them for users

## The prompt, written down before the render (about 01:59 PST 2026-12-14, commit 76e3b56b27c3; the job was sent at 02:00:57 PST)

Scene B's start picture, last picture and sheet are task 1857's files, unchanged
(first.png 6b6e0e12..., last.png 78f0b210..., sheet.png 448ca5a8...; `/home/smarton/fasth3/data/t1857/in-B/`).
Task 1857's prompt (sha256 f4b8dfae186d...) with two sentences changed and nothing else:

- "A slow, steady camera pan from left to right along a quiet old-town street at midday."
  became "A still, locked-off camera looks along a quiet old-town street at midday."
- "... parked bicycles slide across the frame as the camera keeps panning at an even speed."
  became "... parked bicycles stay where they are in the frame; the camera does not move."

File: `tt-project/t1873/in-B/prompt.txt`, sha256 1ac08a60e9eafb91199d73c50d7d3f14969f5e5b2fb8c37f7a87ae9c5cc8e281, 923 bytes:

> For the target video, the cat shown in <Picture 1> is fully referenced. Reference sheet: Top Row (Character): one cat, shown in two large views and in six smaller poses. Middle Row: two close views of the cat's head, the red postbox and the parked bicycles of the scene, and one more view of the cat. Bottom Row (Setting): the old-town street with its stone facades. Generated video: A still, locked-off camera looks along a quiet old-town street at midday. Stone facades, painted shop signs with clear lettering, a red postbox, wrought-iron balconies and parked bicycles stay where they are in the frame; the camera does not move. The cat of the reference sheet walks slowly along the pavement past the red postbox and the bicycles, then slips into a doorway and is gone. A young woman in a yellow raincoat stands still by a doorway, reading a paper map. Nothing else moves. Soft street ambience and a distant church bell.

Known before the render: the start picture and the last picture of scene B show two stretches of the street (they differ
by a pan), so with first + last a still camera contradicts the pictures. The clip with a start picture only is the one
where the camera can truly stay still.

## Plan

- One broker job on yyz2-d30u08 (kit `templates/broker-box/send.sh`, budget 570 s, `-t 600`, preemptable): cell B-fl,
  arm tw then arm s7, seeds 42-44, the same start noise per seed for both arms. Scripts: `chain1873.sh`, `box1873.sh`,
  `drive1873.py`, `read1873.py` = task 1857's with the names changed.
- One addition to the driver (`_extra_start`): if 110 s or more are left after the s7 clips of B-fl are saved, the same
  process renders one clip of cell B-start (sheet + start picture only) on seed 42. It never changes the cell's state
  files and is never a reason to send the job again. Its noise is that of task 1857's B-start s7 seed 42 clip.
- Read by `tt-project/t1857/RULE-fl.txt` (unchanged), six frames per clip and the last second.
- Part 1 (VBench rows of cell A-fl): `fasth3-score-bean up` said no route at 01:50 PST (yyz2-d30u08: the parity clip
  has not passed; yyz2-c21u08: no answer). Tried again before the hand-off; never scored on blx04.

## State at 02:06 PST 2026-12-14 (run 7303)

- The one device job: broker job 102 on yyz2-d30u08, tag `bfla`, sent 02:00:57 PST by
  `ttp detach bfl1873 --idle-ok "waits on the yyz2-d30u08 broker" -- bash tt-project/t1873/chain1873.sh`.
  Log `tt-project/state/runs/7303/bfl1873.log`, rc file `tt-project/state/runs/7303/bfl1873.rc`
  (`ttp detach --check <rc file>`). It queued behind Quad's preemptable job 099. Kit state: `tt-project/t1873/broker/`.
- Files on the box: `/mnt/raid/smarton/fasth3-d30u08/t1873/` (ledger entry #10303 of yyz2-d30u08, expires in 7 days).
- The start-only clip (s7, seed 42) is rendered inside the s7 process after the cell's `done` file, only with 110 s
  left; rows in `out/B-start/s7/results.jsonl`, a "no room" or error line in `out/B-start/extra.jsonl`.
- Part 1: `fasth3-score-bean up` at 02:05 PST: rc 75, no usable route (yyz2-d30u08: the parity clip has not passed
  on the host; yyz2-c21u08: no answer). Nothing scored; never on blx04.
- Next: when the rc file exists, `ttp copy -- rsync -a --exclude frames.yuv
  yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1873/out/ /home/smarton/fasth3/data/t1873/out/`, then
  `python tt-project/t1873/read1873.py /home/smarton/fasth3/data/t1873/out B-fl tw,s7` (and `B-start s7`), the look,
  the post step (equal encodes and pairs), the section in `/home/smarton/fasth3/private/fl2v-ref/CELLS-base.md`.

## State at 02:14 PST 2026-12-14 (after the job)

- Job 102 on yyz2-d30u08 (broker, tag bfla): RC 0, 381 s, ended 02:10:46 PST. All seven clips are there: B-fl tw and s7 on
  seeds 42-44, and B-start s7 seed 42 (the start-only clip fit). No further device job for this read.
- Rows and look frames copied to `/home/smarton/fasth3/data/t1873/out/` (frames.yuv stay on the box; ledger #10303 open).
- Rows (luma lines are read on raw clips; the serving host corrects them for users; P 131.2, last picture 103.1; host load
  44-53, chip clock 1350 MHz: seconds not clean):
  - B-fl tw s42: f8 -13.2 f24 -28.4 f120 -42.2 M-P -42.2 kept no | last -3.9 ok | flash 0.25 jump 7.79 fade -0.3 none bad | 12.9 s
  - B-fl tw s43: f8 -11.2 f24 -22.5 f120 -41.9 M-P -49.8 kept no | last -3.8 ok | flash 0.20 jump 2.55 fade +0.6 none bad | 12.5 s
  - B-fl tw s44: f8 -9.2 f24 -32.6 f120 -46.7 M-P -48.6 kept no | last -3.6 ok | flash 7.60 jump 31.82 fade +53.0 all bad | 12.5 s
  - B-fl s7 s42: f8 -14.2 f24 -20.3 f120 -37.1 M-P -38.0 kept no | sharp/tw 1.06 1.11 | last -2.5 ok | flash 0.29 jump 10.54 (m 4.55) fade +0.7 none bad | 23.6 s
  - B-fl s7 s43: f8 -12.1 f24 -17.5 f120 -33.2 M-P -32.6 kept no | sharp/tw 1.13 1.07 | last -3.5 ok | flash 0.17 jump 2.50 fade +0.2 none bad | 23.2 s
  - B-fl s7 s44: f8 -9.8 f24 -17.1 f120 -34.8 M-P -32.5 kept no | sharp/tw 0.97 1.13 | last -3.0 ok | flash 0.49 jump 9.68 fade +1.9 none bad | 23.0 s
  - B-start s7 s42 (start picture only): f8 -7.6 f24 -14.0 f120 -20.5 M-P -19.7 kept yes | 24.9 s (first clip of its shape)
- 'level kept' fails on all three s7 seeds in B-fl, so s7 passes 0 of 3 there by RULE-fl.txt whatever the look says:
  the end sentence is 'holds on scene A only; no fix known for LightX2V with picture references and first + last'.
- First look (small frame): tw s42 frame 120 has the reference sheet laid over the street (panels, black bars).
- Written and committed, not yet run: `post1873.py` (box CPU post step, pairs), `page1873.py` (table + page; needs
  `look1873.json` beside it).
- Next: (1) post step on the box's CPUs, detached, then copy `post/` here; (2) the look per seed by subagents on
  `out/B-fl/<arm>/s<seed>/full-fNNN.jpg`, then `look1873.json`; (3) page under
  `/home/smarton/fasth3/private/fl2v-ref/s7-still/`; (4) section in CELLS-base.md, ROWS note; (5) retry
  `fasth3-score-bean up` for Part 1 (down at 02:05 PST: no parity file for yyz2-d30u08, yyz2-c21u08 silent);
  (6) result.json.

## State at 02:24 PST 2026-12-14 (look done, post step done, page table built)

luma lines are read on raw clips; the serving host corrects them for users

- The look is in `look1873.json` (three readers, one per seed, then seven frames checked by the task). In every clip
  the camera pans right although the prompt holds it still. Reference held 3 of 3 on both arms; look clean 0 of 3 on
  both arms; frame 242 matches the last picture in all six clips; no dissolve in the last second.
- Verdicts by `tt-project/t1857/RULE-fl.txt`: B-fl s7 pass 0 of 3, B-fl twin pass 0 of 3, B-start s7 seed 42 fail
  (level kept, reference held, look not clean: the frame is the sheet layout from frame 120).
- End sentence to write: 'holds on scene A only; no fix known for LightX2V with picture references and first + last'.
  No preset, no further job.
- Post step on the box: first run failed in `pair()` (390 high, not a multiple of 4); `post1873.py` now uses 368 + 24;
  second run ended with POST DONE. Still-area flicker, raw / equal encode (x264 veryfast crf 23), grey levels:
  s7 s42 4.08 / 3.86, s43 7.83 / 7.52, s44 8.68 / 8.37; twin s42 5.29 / 5.03, s43 6.84 / 6.52, s44 8.63 / 8.32;
  start-only s7 s42 1.93 / 1.66. Ratio s7 / twin on the equal encode: 0.77, 1.15, 1.01. No TT Console clip of scene B
  exists, so no 'at or under Console' line.
- Detached steps of run 7303: `cp1873b` (copy of the box's post folder to `/home/smarton/fasth3/data/t1873/post/`,
  136 MB, still running at 02:23 PST), `vb1857` (the VBench list of cell A-fl through fasth3-score, no route option;
  `fasth3-score-bean up` said not usable at 02:05 and 02:20 PST: d30u08 has no parity clip passed, c21u08 does not
  answer). Never end vb1857 by hand.
- Page: `python_env/bin/python tt-project/t1873/page1873.py /home/smarton/fasth3/data/t1873
  /home/smarton/fasth3/private/fl2v-ref/s7-still` ran (TABLE.md, rows.json, index.html there); the four
  `pair-*.mp4` files still have to be copied in from `/home/smarton/fasth3/data/t1873/post/`, then run it again.

Next: 1. dated section at the end of `/home/smarton/fasth3/private/fl2v-ref/CELLS-base.md` and the same text as
`tt-project/t1873/SECTION-cells-base.md`; 2. `ttp note "ROWS sheet scene B still: ..."`; 3. pairs into the page
folder when the copy ends; 4. read `vb1857.rc`; rows or the owed cell; 5. box-hours row (381 s), `tp-commit --check`,
result.json (no_push; cells; ledger entry #10303 open).

## State at 02:33 PST 2026-12-14 (everything of Part 2 done; VBench still owed; only result.json left)

- Part 2 done: job 102 read, look written (`look1873.json`), page with four playable pairs and the per-seed table at
  `/home/smarton/fasth3/private/fl2v-ref/s7-still/` (index.html, TABLE.md, rows.json, pair-*.mp4), background
  stability rows at `/home/smarton/fasth3/data/t1873/bg/table.md`, dated section appended to
  `/home/smarton/fasth3/private/fl2v-ref/CELLS-base.md` (copy: `SECTION-cells-base.md`), notes `FIRST sheet scene B
  still:` (02:09 PST) and `ROWS sheet scene B still:` (about 02:26 PST) posted.
- Result: B-fl arm s7 pass 0 of 3, twin 0 of 3, B-start s7 seed 42 fail. 'holds on scene A only; no fix known for
  LightX2V with picture references and first + last'. No preset, no further job.
- The start and last pictures of scene B are a pan apart (checked by eye: `data/t1873/post/chk-first-last.jpg`), so a
  clip with both pictures has to move whatever the prompt says.
- Part 1 (VBench A-fl): not scored. `vb1857` ended rc 75, route none (yyz2-d30u08: no parity clip passed;
  yyz2-c21u08: does not answer; no exabox node usable). `fasth3-score-bean up` did not answer in 50 s at 02:31 PST.
  A 'still owed' line is under task 1857's section of CELLS-base.md. Next: once `fasth3-score-bean up` passes, run
  `ttp detach vb1857 --idle-ok 'waits on the scoring host' -- tt-project/harness/bin/fasth3-score --list
  /home/smarton/fasth3/data/t1857/vb/list.txt`, then `python_env/bin/python tt-project/t1873/vbrows.py --write
  "<time> PST"` and the note `ROWS vbench A-fl:`. This goes to a `continue:` follow-up.
- Coordinator update of 02:30 PST (order 5771, a LightX2V forward-1 device job): another task's work; nothing changed
  here for it (acked by note).
- Box: `/mnt/raid/smarton/fasth3-d30u08/t1873/` (2.7 G) stays under ledger entry 10303 (7 days). Nothing of this
  task runs on the box.
- Left: `tp-commit --check`, result.json (status done, no_push, cells sceneB-still-fl-s7 and sceneB-still-fl-twin,
  the `continue:` follow-up for vbench-A-fl).
