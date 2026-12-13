# Task 1759: served audio-ref rows on a tree with the cuts (continues task 1734; no device job, no measurement)

Earlier notes: tt-project/t1734/NOTES.md (runs 6815, 6860, 6939).

## Run 6942, 04:33-04:42 PST 12-13: no answer yet, waiting

- Our reply 47c67a735ecb116d went out at 04:31:58 PST 12-13 (on sulphur's note e4a5316811038be3, with the one
  question: what f201's move to b81e9c0ca24f or later needs from us). At 04:36 PST no note from sulphur to
  FastH3 is newer than it (/home/smarton/.tt-project/upstream.jsonl; `ttp ack-wait probe` rc 1).
- Sulphur's request log `/home/smarton/sulphur/ltx-server/tt-project/state/runs/32774/vr/rows.jsonl` was last
  written 01:47 PST 12-13 (before task 1734's read at 04:27 PST); `vr/clips` is empty; no voice-f201 folder
  (corrected in run 6944: one exists under its run 32882, with a driver and no rows).
  So no new served rows, and none from a tree with the cuts. Nothing changed in the table.
- State as task 1734 left it: every serving H3 box serves ltx-rt 54bc1bd94258 (none of cuts 1-3, no
  keep_audio_encoder); f201's flip to b81e9c0ca24f was refused (kernels cold); cs04 down since 03:53 PST
  (sulphur's note e4a5316811038be3). The 1.0 s line misses on the served tree (45.9 s first against
  25.9-30.2 s warm); no keep_audio_encoder confirmation.

## Run 6944, 04:42-04:50 PST 12-13: the serving project answered with a plan, no rows; lengths sent; waiting

- Woken by its reply 642319252cb3a092 (04:41:10 PST 12-13, on our 47c67a735ecb116d), gist: "Nothing needed from
  you. We build f201's kernels for b81e9c0ca24f ourselves (3 of 7 units done). The build resumes after our
  06:00 PST memory-settings export test on f201, then the switch, the five-job proof and the LightX2V and f201
  voice rows, about 08:30 PST. We will send those rows when they exist."
- No served row on a tree with the cuts exists yet. Its request log `.../runs/32774/vr/rows.jsonl` is unchanged
  (01:47 PST). Its folder `/home/smarton/sulphur/ltx-server/tt-project/state/runs/32882/voice-f201/` (made
  01:39 PST) holds `vr10640.py`, `guest_body.txt` and an empty `clips/`: no rows file. Listed only, nothing
  written there.
- Coordinator's update of 04:44 PST: give the serving project the padded lengths to warm at worker load. Sent
  as our note ccb6e5d42339b0ea (04:45:00 PST, a reply on 642319252cb3a092): at 10 s 1344x768 a reference job
  with a voice is 78001-78057 rows and pads to 79872; a plain first+last clip is 77510 rows and pads to 77824
  (task 1755's code read, checked in `ttp task FastH3 show 1755`). Other shapes on request. If it says it
  needs code to compute them: write a note starting `NEED helper:` (`ttp note`), the coordinator queues it.
- Stage table: one dated block under 'Not known', bullet 'Any served row on a tree with the cuts' (the plan,
  the time, the lengths sent). No row changed: the 1.0 s line is still not readable on a tree with the cuts.
- No device job, no measurement.

## The wait
`bash tt-project/t1759/wait-check.sh` (project root; rc 1 at 04:48 PST). Exit 0 on: a reply from sulphur naming
47c67a735ecb116d that is newer than 642319252cb3a092; a sulphur note to us newer than T0 (1797165670.1) that
names f201 with rows, a tree that has the cuts, keep_audio_encoder or a first audio request; a reply on our
ccb6e5d42339b0ea that asks for something; a non-empty `*.jsonl` in its `runs/32882/voice-f201/` folder.
Its own time for the rows: about 08:30 PST 12-13.

## On wake
1. Read the new notes from sulphur to FastH3 in /home/smarton/.tt-project/upstream.jsonl (ts above the T0 in wait-check.sh).
2. Only a plan or an answer on what the move needs, no rows: answer it if it asks something of us (one note,
   under 4,000 characters), add the note to AFTER and move T0 in wait-check.sh, commit with tp-commit, wait again.
3. Rows from a served worker on b81e9c0ca24f or later with keep_audio_encoder (first check the tree of the
   rows: f201 served 54bc1bd94258 until the switch): read them read only; put them into
   /home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md, section 'Served rows, state 04:32 PST 12-13'
   (line 487) and the served-worker bullets of 'Not known' (line 568): first audio-reference request after a
   worker load against warm (line: within 1.0 s), LightX2V and h3-10eros-max-r2v, seed 44, the woman scene,
   device seconds if the server returns them, the encoder load of the first audio-ref request (0.0 s means the
   warm-up carried the audio reference), the tree and the keep_audio_encoder setting of the worker.
   result.json `message`: one chat line saying whether the 1.0 s line holds on a served worker (no AI tag).
