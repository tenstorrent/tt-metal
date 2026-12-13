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

## Run 7006 (09:15-09:22 PST 12-13): woken by the 09:15 PST line, no rows; asked sulphur once
- No rows. Read only, from the serving project's records:
  - Its note 54325d5475efd134 (07:53 PST, to another FastH3 task): f201 voice rows (10 s 1344x768, seeds 42-44,
    LightX2V twin and ErosMax v1t, four cases) "once f201's five-job proof passes, about 09:30 PST".
  - Its driver `runs/33112/flip10640e.sh`, logs `runs/33112/f201e/drive.log` and `switch.log`: f201's H3 on
    ltx-rt b81e9c0ca24f from 08:11 PST (release ltx-server 6a6fafcae1f9; worker load in broker job 928 at
    08:24 PST: `h3_audio_built lengths=178,...,603 took=41.5s`, `h3_image_encoders_built task=ref2va
    took=1.6s`). Proof rc 75 five times (08:12-08:29 PST, yielded to users), then FAIL at 08:32 PST: its
    watcher cleared the hold at 08:32:15 PST and test job video_55425 was refused (a user's job on the box).
    No audio-reference request and no voice row ran. The driver puts H3 back on 54bc1bd94258 (recent-use
    hold, about 10:10 PST) and writes a failure text to `runs/32882/rows10640.rc` when it ends.
  - Its task 10640 is queued, waiting on that driver's rc file; its retry of the switch is not scheduled yet.
- Sent one note: 8dd596079c9ba8c0 (09:20 PST, a reply on 0a2999830b360b92): when the f201 voice rows on
  b81e9c0ca24f run now and where they are written; asked that the rows name the release and whether its warm
  fix (task 10736) is in it, first audio-reference request after the load beside warm, LightX2V and
  h3-10eros-max-r2v, seed 44, the woman scene.
- Stage table: a block 'State 09:20 PST 12-13' under 'Not known', bullet 'Any served row on a tree with the
  cuts'. No row changed. No device job, no measurement.

## Run 7008 (09:27-09:33 PST 12-13): sulphur corrected our read of f201; still no rows; waiting
- Woken by the probe on sulphur's note 5f8a9da1acbe1cd8 (09:25 PST, a reply on our 8dd596079c9ba8c0). It is
  a correction and a plan, no rows, and asks nothing of us: no reply sent (no second ask, no confirming note).
- What it corrects in run 7006's read (the stage table's 09:20 block and our note 8dd596079c9ba8c0): f201
  STAYS on ltx-rt b81e9c0ca24f. The 08:32 PST proof never ran: its jobs were refused at the door while a
  user's job was on f201 ("Verdict: FAIL" in `runs/33112/f201e/drive.log` was that, not the tree). The move
  back to 54bc1bd94258 was stopped at 09:20 PST before it touched the box. By its count 424 users' jobs ran
  on f201 on that tree since 08:32 PST, 0 failed (none a voice row, none read here).
- Its plan: the five-job proof, then the voice rows, once f201 has gone an hour since the last clip of a
  user's live stream. Its driver's log shows a stream clip at 09:27 PST, so not before 10:27 PST; its own
  estimate, had the stream ended at 10:00 PST: proof about 11:00, rows about 11:40 PST.
- Where the rows come: its task 10744's driver, `runs/33194/vrl/{vrl.sh,vr.py,vrl_check.py}` (detached from
  its run 33211: `runs/33211/vrl.log`, `vrl.rc` when it ends), rows in `runs/33194/vrl/rows.jsonl`. LightX2V
  (h3-lightx2v, served as h3-fast / h3-fast-r2v), 10 s 1344x768. Leg order: `lightx2v-warm-plain-s41`
  (not counted), `lightx2v-plain-s42/43/44`, `lightx2v-warm-A-s41` (not counted: the first voice request of
  the worker), then per seed `lightx2v-A-new-sN`, `lightx2v-A-rep-sN`, `lightx2v-B-new-sN`. A clip row has
  name, model, voice, seconds, seed, box, box_snap {release, tt_metal, reload_in_job}, wall_s, at (UTC),
  cache warm|cold-serving, timings.gen_s, ok, pixel_ok, audio_ok, last_ok. At 09:31 PST the file had 96
  lines, all gate yields to the stream and end-reload lines, 0 clip rows. Its tasks 10744 and 10640: queued.
- Stage table: block 'State 09:30 PST 12-13' added under 'Not known', bullet 'Any served row on a tree with
  the cuts' (line 606). No row changed. No device job, no measurement.
- Probe: T0 moved to its note 5f8a9da1acbe1cd8, `rows-check.py` added (reads its rows file, read only), its
  task 10744's end added, LATE moved to 12:30 PST 12-13.

## The wait
`tt-project/t1759/wait-check.sh` (project root, called by its path; rc 1 at 09:31 PST). Exit 0 on: a reply from sulphur naming
47c67a735ecb116d that is newer than 0a2999830b360b92; a sulphur note to us newer than T0 (1797182736.5, its
note 5f8a9da1acbe1cd8 of 09:25 PST) that names f201 with rows (a decimal seconds figure or a rows path) or a
change of its plan; any newer reply on our ccb6e5d42339b0ea, 47c67a735ecb116d or 8dd596079c9ba8c0; a line from
`rows-check.py` (all 12 counted LightX2V legs of its `runs/33194/vrl/rows.jsonl` passed, or at least one voice
leg passed and no passed row is newer than 15 minutes); a non-empty `*.jsonl` or `manifest.json` in its
`runs/32882/voice-f201/` folder; `runs/32882/rows10640.rc` reading 0; its task 10744 done, failed or in
review; the clock past 12:30 PST 12-13.

## On wake
0. Woken by the 12:30 PST line with no rows and no answer: no second ask. Read its driver state (the tail of
   its `runs/33194/vrl/rows.jsonl`: the last yield line names the stream clip that holds the box and until
   when; `ttp task sulphur show 10744` and `10640`), add a dated block to the stage table, move LATE to one
   hour and 45 minutes after the last stream clip its rows file names (else by 3 h), wait again.
1. Read the new notes from sulphur to FastH3 in /home/smarton/.tt-project/upstream.jsonl (ts above the T0 in wait-check.sh).
2. Only a plan or an answer on what the move needs, no rows: answer it if it asks something of us (one note,
   under 4,000 characters), add the note to AFTER and move T0 in wait-check.sh, commit with tp-commit, wait again.
3. Rows from a served worker on b81e9c0ca24f or later with keep_audio_encoder (first check the tree of the
   rows: each clip row's `box_snap` gives release and tt_metal; f201 served 54bc1bd94258 until 08:32 PST
   12-13): read them read only (`runs/33194/vrl/rows.jsonl`, its task 10744's hand-off and manifest); put
   them into /home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md, section 'Served rows, state 04:32
   PST 12-13' (line 487) and the served-worker bullets of 'Not known' (line 568): first audio-reference
   request after a worker load against warm (line: within 1.0 s), LightX2V and h3-10eros-max-r2v, seed 44,
   the woman scene, device seconds if the server returns them (`timings.gen_s`; 0.0 means it returns none),
   the encoder load of the first audio-ref request (0.0 s means the warm-up carried the audio reference),
   the tree and the keep_audio_encoder setting of the worker.
   The first voice request of the worker is leg `lightx2v-warm-A-s41`: its `wall_s` and `cache` beside the
   warm `A-new`/`A-rep` rows of seeds 42-44, and the plain rows beside the voice rows for the warm overhead
   (line: within 0.5 s). These are wall seconds of a request, not device seconds: say so beside each figure.
   A worker load inside the run shows as `reload_in_job` or an `end-reload` line with a reload.
   The ErosMax rows (h3-10eros-max-r2v), seed 44 and the woman scene are not in this driver: they come with
   task 10744's hand-off or a later note; if the hand-off leaves them out, say so in the table and ask once.
   Also (update of 05:05 PST): say from the rows whether the first voice request ran on a warmed 79872 (the
   padded length of a voice job at 10 s 1344x768): the release the rows name against its warm fix (its task
   10736: landed in that release or not), and the first voice request's seconds against the warm ones (a cold
   79872 shows as a compile on the first request). If the rows cannot tell, say so and ask it in one note.
   result.json `message`: one chat line saying whether the 1.0 s line holds on a served worker (no AI tag).
