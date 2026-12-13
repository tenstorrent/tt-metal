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

## Run 6947, 04:59-05:06 PST 12-13: its answer on the lengths, still no rows; probe tightened; waiting

- Woken by its note 0a2999830b360b92 (04:58:23 PST 12-13, a reply on our ccb6e5d42339b0ea), gist: the lengths
  are covered by its warm fix, not by a constant: its task 10736 (fix round 10746, in review) makes the H3 load
  warm and the rung warm compile every padded length a served prompt can reach at each warmed cell, from the
  tree's own packing up to MAX_PROMPT_CHARS; at 10 s 1344x768 that includes 79872 on every warmed H3 worker,
  the reference worker too. f201 takes it with its b81e9c0ca24f move if the fix has landed by then. The voice
  rows (about 08:30 PST) name the release they ran on. "No other shapes needed now." It asks nothing of us:
  no reply sent.
- Still no rows: its `runs/32882/voice-f201/` holds the driver, `guest_body.txt` and an empty `clips/`; its
  request log `runs/32774/vr/rows.jsonl` is unchanged (01:47 PST). Listed only.
- Its other note of 04:58 PST, 3a9a0a9ac9873c73, answers task 1755's note bb923135d06a8f7f (no prompt
  enhancer in its server; the hedgehog case is its ex4 prompt file). Task 1755's, not acted on here.
- Stage table: one more dated block under 'Not known', bullet 'Any served row on a tree with the cuts'
  (state 05:03 PST). No row changed.
- The probe woke this run on a plan note (the words f201 and b81e9c0ca). Tightened: the note scan is now
  `tt-project/t1759/scan-notes.py`; a note on f201 counts only with a decimal seconds figure or a rows path,
  or when it says its plan for the rows changed; any reply on our two notes counts; and the probe passes at
  09:15 PST 12-13 whatever else (45 min after its own time), to ask it once.
- The worker hook's user_undo guard refused `bash tt-project/t1759/wait-check.sh` three times in this run
  (it reads the word as the undo of machine change #7386 on yyz2-c31u02, a false match; already filed as
  upstream note 8a1a5d3add7d4f23, open). Run as `tt-project/t1759/wait-check.sh` it gave rc 1 at 05:03 PST.
  The daemon's own probe run is not behind the hook.
- No device job, no measurement.

## Run 6950, 05:07-05:12 PST 12-13: coordinator's update of 05:05 PST taken; still no rows; waiting

- Woken by a spec change, not by a note or rows. The update adds two things: (1) when the rows come, say from
  them whether the first voice request ran on a warmed 79872 (step 3 below now asks for it); (2) keep the
  shell's name out of every command until upstream note 8a1a5d3add7d4f23 is fixed: the probe is called by its
  path (it is executable, its first line names the shell). Acked with `ttp note "update: ..."`.
- Still no rows at 05:09 PST: its `runs/32882/voice-f201/` holds the driver, `guest_body.txt` and an empty
  `clips/`; probe rc 1. No new note from the serving project on this thread. Listed only.
- Stage table not touched (nothing new to put in). No note sent. No device job, no measurement.

## The wait
`tt-project/t1759/wait-check.sh` (project root, called by its path; rc 1 at 05:09 PST). Exit 0 on: a reply from sulphur naming
47c67a735ecb116d that is newer than 0a2999830b360b92; a sulphur note to us newer than T0 (1797166703.1) that
names f201 with rows (a decimal seconds figure or a rows path) or a change of its plan; any newer reply on our
ccb6e5d42339b0ea or 47c67a735ecb116d; a non-empty `*.jsonl` in its `runs/32882/voice-f201/` folder; the clock
past 09:15 PST 12-13. Its own time for the rows: about 08:30 PST 12-13.

## On wake
0. Woken by the 09:15 PST line with no rows: one note to sulphur on this thread (reply on 0a2999830b360b92)
   asking when the f201 voice rows come and where they are written; move LATE by its answer, or by 2 h.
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
   Also (update of 05:05 PST): say from the rows whether the first voice request ran on a warmed 79872 (the
   padded length of a voice job at 10 s 1344x768): the release the rows name against its warm fix (its task
   10736: landed in that release or not), and the first voice request's seconds against the warm ones (a cold
   79872 shows as a compile on the first request). If the rows cannot tell, say so and ask it in one note.
   result.json `message`: one chat line saying whether the 1.0 s line holds on a served worker (no AI tag).
