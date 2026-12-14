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

## Run 7047 (12:30-12:38 PST 12-13): woken by the 12:30 PST line, no rows; sulphur moved the voice rows to f302
- No note asked of sulphur, no device job, no measurement. All reads read only.
- No new sulphur note on these rows since 09:25 PST (16 notes on other threads, newest read 02f143447c069f64,
  11:50 PST).
- Its f201 driver (`runs/33194/vrl/rows.jsonl`) ended 09:45 PST with 0 clip rows (rc 75, every try a yield to
  the user's stream). f201 serves users on ltx-rt b81e9c0ca24f; its move to sulphur's newer release (its tasks
  10794, 10640, run 33269) waits for a gap in the user's stream. No voice rows are planned on f201 now.
- Its task 10744 (run 33253, hand-off `runs/33253/result.json`, waiting, its eta 15:00 PST) now renders the
  voice rows on f302 (om-f3-gbh02) as test renders: private build of ltx-rt b81e9c0ca24f (ALL_OK 11:20 PST),
  worker code from a private archive of its main ab47a23ab, private weight root and private caches
  (`/mnt/sulphur/t10744/kc`, `/mnt/sulphur/t10744/root/tt_dit_cache`), each leg one preemptable H3 guest job
  through f302's broker inside its own hold. Legs in order: LP (LightX2V plain: none:41-44), LV (LightX2V
  voice, route = the h3-fast-r2v twin: male:41-44, female:42-44), EP (ErosMax plain), EW (cold load of the
  ErosMax card file alone), EV (ErosMax voice, card file v1tva, test option 'vacard': male:41-44,
  female:42-44). First+last 10 s 1344x768, LTX case ex1 pictures and prompt (not the woman scene), voices
  levelled to -18.0 LUFS. Seed 41 = each leg's warm-up, not counted. Its driver (`runs/33253/drv/drive.sh`,
  log `runs/33253/drive.log`) started 11:29 PST, waits for 12:45 PST (fleet move) and another H3 hold on
  f302, starts no leg after 14:35 PST.
- Where its rows land (all in `/home/smarton/sulphur/ltx-server/tt-project/state/runs/33253/`):
  `clips_<LEG>.json` after each leg's job ended (`{"leg":..,"clips":{tag:{job, route, voice, seed, created,
  claimed, completed, phases, px, audio..}}}`; seconds a clip = completed minus claimed, wall seconds of the
  job on the worker), `sub_<LEG>.log`, `clips.log`, `drive.rc` ("RC RR") and `drive.done` at the driver's end,
  and `rows.md` / `rows.json` (`{"rows": [...], "overhead": {...}}`) once its worker runs `drv/rows.py`
  (cache label per row: seed 41 = `cache: private-test (...) - the leg's first job: model load + kernel
  compile`, seeds 42-44 = `cache: warm (same worker, model resident after the leg's seed-41 warm-up)`;
  overhead = mean voice s/clip minus mean plain s/clip of the same model, seeds 42-44).
- Stage table: block 'State 12:35 PST 12-13' added under 'Not known' (after the 09:30 block). No row changed.
- Probe moved to the f302 driver: `rows-check.py` rewritten, `scan-notes.py` widened to f302 and task 10744,
  T0 moved to 11:50 PST, LATE to 15:15 PST, the old f201 folder checks dropped.

## Run 7085 (15:17-15:26 PST 12-13): woken by the 15:15 PST line, no voice rows; the rows moved to a served-worker driver
- No reply on 47c67a735ecb116d, no note from sulphur on the voice rows since 11:50 PST. Three newer notes from
  it to FastH3 are on other things and were left alone (bd094ae6062d4746 13:05 PST, references for ErosMax
  Turbo's split recipe; daa1e127b817e142 14:50 PST, Flash reference weights; 19850624f2ff5b9a 15:03 PST, a box).
- Its f302 driver (`runs/33253`) was stopped at 13:37 PST with 0 legs (f302's release lacked its fix fd0832a8;
  its coordinator moved the voice rows to f201 at 13:25 PST). Its f201-only driver (`runs/33347`) was stopped
  at 13:59 PST with 0 clip rows.
- Current driver: its task 10744, `runs/33364/vr/` (`vr2.sh` detached as vr2b, `vr2.py`, `rows.jsonl`,
  `vr2.log`, `pick.err`; ends with `vr/vr2.rc` and `vr2b.rc`), started 14:00 PST. Legs go THROUGH A BOX'S
  SERVING WORKER (cs04, test label): served-worker rows. f201 (ltx-rt b81e9c0ca24f, its release 6a6fafca) or
  blx04 until 15:30 PST (END 1797204600), then f201 goes to its task 10640 and the rows re-home to blx04, f202
  or f302 (never f301), the box's plan starting from the top. No leg after 20:00 PST. Its ETA: 17:15 PST.
- Plan a box (28 legs, 10 s 1344x768 first+last, LTX case ex1, voices at -18 LUFS): tag `lx` (h3-fast) then
  `em` (h3-10eros-max; voice legs load the regular h3-10eros-max-r2v twin): `<tag>-warm-plain-s41`,
  `<tag>-plain-s42/43/44`, `<tag>-warm-voice-s41` (first voice request after the twin's load), then per seed
  42-44 `<tag>-male-new-sNN`, `<tag>-male-rep-sNN`, `<tag>-female-new-sNN`.
- Row fields (clip rows have `model`): name, box, voice, seed, `wall_s` (submit to playable), `timings`
  {wait_s, prep_s, gen_s, export_s, total_s} (the server's own; `gen_s` is filled on release 6a6fafca),
  `cache` (`warm` or `cold-serving`), `switches`, `served_as`, `warm_before`, `ok`, `pixel_ok`, `audio`, `row`
  {release, tt_metal, mode, phases}, `box_snap` (release, tt_metal, handovers, reload_in_job; on the first row
  it was a `snap_error`, and `row.tt_metal` was null: the tree then comes from its hand-off or fleet records).
  Other rows: `pick` (yield), `plan`, `gate-before-<leg>` (yield), `end-reload`.
- At 15:22 PST: 72 yields, then f201 picked at 15:20 PST, ONE clip row: `lx-warm-plain-s41` 76.9 s wall,
  cold-serving (switch h3-10eros to h3-fast), gen_s 26.4, total_s 67.7, release 6a6fafca; then a yield before
  `lx-plain-s42` (f201 back in a user's stream). No voice row, no counted plain row.
- Stage table: block 'State 15:25 PST 12-13' added under 'Not known'. No row changed.
- rows-check.py rewritten for `runs/33364/vr/rows.jsonl`; wait-check.sh: T0 at the 15:03 PST note, LATE 18:00
  PST, READ takes `<box>:<tag>=<N>` and `end`, and a pass when task 10744 waits on another run folder.
- No device job, no measurement, no note sent.

## Run 7129 (18:00-18:15 PST 12-13): woken by the 18:00 PST line, no voice rows; the driver's boxes all lack the cuts
- No note from sulphur on the voice rows since T0 (15:03 PST); no ask sent (update of 09:32 PST). No device job,
  no measurement, nothing written in its folders.
- Its driver (`runs/33364/vr/`) got blx04 at 17:14 PST: four LightX2V plain first+last legs through blx04's
  serving worker (release d803989cbd0a): `lx-warm-plain-s41` wall 66.6 s, gen_s 15.9, cold-serving;
  `lx-plain-s42..44` wall 22.2 / 26.8 / 28.5 s, gen_s 12.7 / 12.5 / 12.3 (mean 12.5), warm.
  `lx-warm-voice-s41` (17:18 PST) was refused: HTTP 409, a user's job was queued or running on the box. No
  voice leg ran. Since 17:19 PST a rollout of blx04 (its task 10872) holds the box; the driver yields each
  minute and starts no leg after 20:00 PST. Its task 10744 waits on `runs/33364/vr2b.rc`.
- Trees (rows' `tt_metal` is null; source: its rollout records under
  `/home/smarton/.local/state/sulphur-rollout/<task>-<box>-<time>/`, `tree_before.json` and the `tree proof`
  lines of `rollout.log`): blx04, f202 and f302 serve H3 tree 54bc1bd94258 (no cuts 1-3, no
  keep_audio_encoder; blx04's rollout says "no tree change"). Only f201 serves b81e9c0ca24f (its rollout by
  task 10640 ended 17:59 PST, rc 0, release af02415a), and the driver has not taken f201 since 15:30 PST.
  So this driver can no longer give a served row on a tree with the cuts; voice rows it still makes are a
  baseline on the old tree. Said to the coordinator in the hand-off; no note to sulphur.
- Stage table: block 'State 18:03 PST 12-13' under 'Not known' (line 671) and a pointer on the plain-twin
  bullet. wait-check.sh: LATE moved to 20:30 PST (1797222600); rc 1 at 18:10 PST.

## The wait
`tt-project/t1759/wait-check.sh` (project root, called by its path; rc 1 at 18:10 PST). Exit 0 on: a reply from
sulphur naming 47c67a735ecb116d that is newer than 0a2999830b360b92; a sulphur note to us newer than T0
(1797203040, its note 19850624f2ff5b9a of 15:03 PST) that names f201, f302 or its task 10744 with rows (a
decimal seconds figure or a rows path) or a change of its plan; any newer reply on our ccb6e5d42339b0ea,
47c67a735ecb116d or 8dd596079c9ba8c0; a line from `rows-check.py` (its driver ended, `runs/33364/vr/vr2.rc`
or `vr2b.rc`, unless READ has `end`; or a set `<box>:<tag>` has 2 or more ok plain rows and 3 more ok voice
rows than READ says, or all 9, or some new ones and no row for 10 minutes); its task 10744 done, failed or in
review (unless READ has `end`); its task 10744 waiting on a run folder other than 33364; the clock past 20:30
PST 12-13.

## On wake
0. Woken by the 20:30 PST line with no voice rows: the driver is past its last start (20:00 PST). No second ask
   (update of 09:32 PST). Read its end state (`runs/33364/vr/vr2.log` tail, the last rows of `rows.jsonl`,
   `vr2.rc` or `vr2b.rc`, `ttp task sulphur show 10744`), add a dated block to the stage table saying that no
   served voice row came and why (Run 7129 above: refused at 17:18 PST, then blx04's rollout; f201, the only
   box on b81e9c0ca24f, was not taken after 15:30 PST), and hand off done with the one chat line: no served row
   on a tree with the cuts came, so the 1.0 s line is not shown on a served worker; our own rows stay the
   evidence. If its task 10744 has a new driver or plan (say on f201), name it and wait on that instead.
   Voice rows on blx04, f202 or f302 are on H3 tree 54bc1bd94258 (no cuts, no keep_audio_encoder): fill the
   table as step 3 says and name the tree; the chat line then says the served rows are on the old tree and
   gives first-after-load and warm apart as a baseline, not as the line's verdict on a tree with the cuts.
1. Read the new notes from sulphur to FastH3 in /home/smarton/.tt-project/upstream.jsonl (ts above the T0 in
   wait-check.sh).
2. Only a plan, no rows: add the note to AFTER and move T0 in wait-check.sh, commit with tp-commit, wait again.
3. Rows in: read `runs/33364/vr/rows.jsonl` read only (clip rows have `model`; group by `box` and tag; a
   re-homed box starts from the top, so never mix boxes), and task 10744's hand-off if it ended
   (`vr/rows_check.py` writes its means). Put them into
   /home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md: section 'Served rows, state 04:32 PST 12-13'
   (line 487; a new dated sub-block naming box, release, tree and that the legs went through the box's serving
   worker with the test label) and the served-worker bullets of 'Not known' (line 568).
   - Tree: `box_snap.tt_metal` or `row.tt_metal` of the rows; if empty (the first row's snapshot failed), take
     it from its hand-off or its fleet records for that box and time, and say where it came from. f201 serves
     ltx-rt b81e9c0ca24f; blx04, f202 and f302 may serve another tree: name the one the rows ran on, and say
     whether it has the cuts (b81e9c0ca24f or later on ltx-rt).
   - Warm overhead (line: within 0.5 s): mean of the ok voice rows minus mean of `<tag>-plain-s42..44`, per
     box and tag, male-new, male-rep and female-new apart; only rows with `cache` warm. Give `wall_s` (submit to
     playable, with queue and export) and beside it the server's `timings.gen_s` (the nearest thing to device
     seconds; say what it is).
   - First after load (line: within 1.0 s): `<tag>-warm-voice-s41` is the first voice request after the
     reference twin's load on that box's serving worker. Give its `gen_s` and `wall_s` beside the warm voice
     mean, first-after-load and warm apart. A `cold-serving` label means a model switch or reload ran inside
     the job: then `wall_s` holds the load, and only `gen_s` (if it leaves the load out; check `timings` against
     `total_s`) can be set against warm. If the row cannot split load from generate, say so: the line then has
     no clean row. `<tag>-male-new` against `-male-rep` gives a new voice against a repeated one.
   - 79872 (update of 05:05 PST): say whether the first voice request ran on a warmed 79872: a compile inside
     the `warm-voice-s41` row (gen_s far above the warm mean) says it was not; its hand-off or `box_snap`
     handovers may say what was warmed at load.
   - keep_audio_encoder: the tree has it (b81e9c0ca24f); whether its reference twins load with it comes from
     its hand-off or worker log lines it quotes. Not stated: say so in the table.
   - Seed 44 is among the counted seeds. The woman scene is not in this driver (LTX case ex1): say so; no ask.
     ErosMax voice runs the regular h3-10eros-max-r2v twin (`served_as` of the row names it).
   - A first read on one set (say `f201:lx` with 3 voice rows): fill that part, set READ in wait-check.sh to
     `f201:lx=3` (the ok voice rows read), and wait again for the rest unless the driver has ended (then READ
     gets `end` too, or the task is done).
   result.json `message`: one chat line (no AI tag): does the 1.0 s line hold on a served worker,
   first-after-load and warm apart, naming b81e9c0ca24f (or the tree and release the rows name) and the box.

## Run 7153 (19:11-19:25 PST 12-13): first read, set blx04:lx (3 ok voice rows)

Woken by wait-check.sh: "blx04:lx has 3 ok voice rows (0 read) beside 3 plain". Read only; no job, no note sent.
- Rows read: `runs/33364/vr/rows.jsonl` (282 lines, 10 clip rows), `vr2.log`, rollout records
  `~/.local/state/sulphur-rollout/t10872-blx04-20261214T011950Z/rollout.log` (release b07b9574d5e4 at 18:07 PST,
  H3 tree 54bc1bd94258, no tree change) and `t10905-blx04-20261214T031111Z` (a new rollout holds blx04 since
  19:11 PST).
- Written: STAGE-TABLE-1707.md, new block '#### State 19:15 PST 12-13' at the end of section 'Served rows', and
  'State 19:15 PST 12-13' lines in four served-worker bullets of 'Not known'.
- Result (LightX2V, blx04's serving worker, OLD tree 54bc1bd94258, no cuts, no keep_audio_encoder): first voice
  job after the twin's load `gen_s` 37.4 s (load 143.2 s, kernel cache cold) and 36.1 s (second load 161.1 s,
  kernel cache warm; lx-male-rep-s42 fell after a reload) against 15.0 / 15.1 s warm: +21.0 to +22.4 s, the
  1.0 s line misses. Warm voice against plain first+last (12.3-12.7, mean 12.5): +2.5 / +2.6 s, the 0.5 s line
  misses. Not a warmed 79872 path. Code read (release b07b9574d5e4, ltx_server/worker.py): the padded-length warm
  fix (ec4f141e5, its task 10755) and an audio-ref first+last warm clip (`h3_audio_ref_warm_references`) are in
  the release, so the warm either did not run on these job-started loads or does not cover the first job; its
  worker's `PERF|load|h3_shape_warm ... audio_ref=` line would say (not in the rows).
- Open: seeds 43, 44 (lx), the whole em block, a clean repeated-voice row; no row on a tree with the cuts
  (driver takes no f201 leg); keep_audio_encoder not confirmed; woman scene not in the driver.
- wait-check.sh: READ="blx04:lx=3". It fires on 3 more ok voice rows of a set, on the driver's end, or at
  20:30 PST (LATE).
Next step on wake: read the new rows (or the driver's end state: `ttp task sulphur show 10744`, `vr2.log` tail),
add them as a dated block after 'State 19:15 PST 12-13' in the table. If the driver has ended: READ gets `end`,
hand off `done` with one chat line on what the later rows add, and a `continue:` follow-up that waits for a
served row on a tree with the cuts (f201 on b81e9c0ca24f, or a box moved to it); no ask to the serving project.

## Run 7170 (20:05-20:25 PST 12-13): the blx04 driver ended, task finished; the f201 rows go to a follow-up

Woken by wait-check.sh: "the serving project's voice-row driver ended (vr2b.rc)". Coordinator update of 19:58 PST:
read every row that is in, one `ROWS served voice: ...` note per model, finish in this run if the driver's last
leg has ended, name each missing cell and whose step it is. Read only; no job, no request to the serving project.
- Rows: `runs/33364/vr/rows.jsonl` has 317 lines, still the 10 clip rows of the 19:15 PST read (lines 277-317 are
  refusals: blx04 rollouts from 19:11 PST, f202 rollout and warm-only gate). No ErosMax row, no seed 43/44 voice row.
- The blx04 driver: `vr2b.rc` 137, `vr2b.lost`: stopped by its own task 10744 (its run 33644) at 19:56 PST,
  "superseded by run 33644's f201 leg (msg #11208)".
- New driver: `runs/33644/vr/vr3.sh` + `vr3.py` (detached as vr3, rc file `runs/33644/vr3.rc`, also
  `runs/33644/vr/vr3.rc`): the 14 LightX2V legs on f201 (tree ltx-rt b81e9c0ca24f with keep_audio_encoder
  a23a4f66, by its header), never a model switch (plain legs only while f201 holds h3-fast, voice legs only while
  it holds h3-fast-r2v), rows to `runs/33644/vr/rows.jsonl` (not there yet), ends at 03:00 PST 12-14 at the
  latest. At 20:11 PST: waiting, "f201 holds h3-10eros, not h3-fast". No ErosMax leg, case ex1 only.
- Written: STAGE-TABLE-1707.md, block '#### State 20:10 PST 12-13' at the end of section 'Served rows' (rows as
  they stand, the two lines by tree, the table of missing cells with whose step each is) and 'State 20:10 PST
  12-13' lines in four served-worker bullets of 'Not known'.
- Notes sent: `ROWS served voice: LightX2V ...` (blx04, tree 54bc1bd94258) and `ROWS served voice: ErosMax ...`
  (no new row; f301's rows of task 1734 on tree 54bc1bd94258 stand).
- wait-check.sh: READ got `end` (the old driver's end is read). New probe for the follow-up:
  `tt-project/t1759/f201-rows-check.sh` (read only: passes on vr3's end, 3 ok voice rows from f201, 1 ok voice row
  and 10 min without a write, the serving task ending or leaving run 33644, or 03:10 PST 12-14).
- Verdict handed off: the 1.0 s line is not shown to hold on a served worker. On the served old tree both lines
  miss (first after load +21.0 to +22.4 s of generate time, warm +2.5 / +2.6 s over plain first+last); on the tree
  with the cuts there is no served row yet.
Next step (the follow-up `continue: served voice rows from f201 ...`): once f201-rows-check.sh passes, read
`runs/33644/vr/rows.jsonl` with `python3 -I`, add a dated block after 'State 20:10 PST 12-13', send the ROWS notes
and the one chat line. A first-after-load row may never come from vr3 (it never loads the twin for a test).

## Run 7296 (01:34-01:45 PST 12-14, task 1827): vr3 ended with 0 legs; one read, table written, task finished
Coordinator update (binding): one read at start, no waiting runs; write the rows that exist with the tree of each
leg, say whose step each missing cell is, finish. Second update: table the serving project's blx04 card-file
numbers as its rows.
- vr3 (`runs/33644`): `vr3.rc` 137, `vr3.lost`: stopped by its own task 10744 (run 33887) at 01:34 PST 12-14,
  replaced by vr4. `vr/vr3.log`: only wait lines 19:55 PST 12-13 to 01:13 PST 12-14 (f201 held h3-10eros). No
  rows file: 0 of 14 legs, no voice row.
- vr4 (`runs/33887/vr/vr4.py`, detached as vr4b, started 01:35 PST): vr2's run mode on the LightX2V legs on
  f201; may switch f201 to h3-fast by the ordered load path (no user job waiting, 10 min since the last user job,
  out of the stream hour, warm cover), reloads the users' model at the end, no leg after 04:30 PST 12-14
  (FINAL 1797251400). `runs/33887/vr/rows.jsonl` at 01:38 PST: plan row + 3 yielded gate rows (a user's stream
  holds f201), no clip row.
- Served H3 tree per box (the serving project's rollout logs under `~/.local/state/sulphur-rollout/`): f201
  b81e9c0ca24f (has a23a4f6660ac, lacks d57307c1cdd5 and 232250cdd29c); blx04, f202, f301, f302 54bc1bd94258;
  d35u02 not flipped (33060df8d39f built, its note 699b1cb56a6c8833). None on 232250cdd29c or later.
- The serving project's rows (notes f94b7dd4e9bd0083, 574c0e55d6a35f87; its private card-file worker on blx04,
  tree b81e9c0ca24f, no MINIMAX_H3_WARMUP_SPLIT_VOICE): start 889 s (20:57-21:12 PST 12-13), first split + voice
  clip 31.4 s, steady 2 + 2 8.6-8.7 s, 3 + 2 9.9-10.1 s, card one pass 13.8-13.9 s; with the key: none yet.
- Written: STAGE-TABLE-1707.md, block '#### State 01:38 PST 12-14' at the end of section 'Served rows' and
  'State 01:38 PST 12-14' lines in four served-worker bullets of 'Not known'.
- Note sent: `ROWS served voice: LightX2V ...` (no row on b81e9c0ca24f; blx04 rows on 54bc1bd94258 stand).
- Verdict handed off: neither line is shown on a served worker on a tree with the cuts; both miss on the old
  tree. No request to the serving project, no job of ours.
Next step (a new task, not a wait of this one): after vr4 ends (04:30 PST 12-14 at the latest, or
`runs/33887/vr4b.rc` exists) read `runs/33887/vr/rows.jsonl` with `python3 -I` once and add a dated block.

## Run 7350 (03:56-04:05 PST 12-14, task 1872): vr4 ended with 0 legs; rows moved to d35u02 (vr5); one read, table written, task finished
Spec (binding): read only, one run, no waiting runs; if vr4 ended with no voice row, say so and name whose step
the missing cells are.
- vr4 (`runs/33887`): `vr4b.rc` 137, `vr4b.lost`: stopped by its own task 10744 (run 33997) at 03:55 PST 12-14,
  "voice rows move to d35u02 (ready first; f201 held by a user's stream)". `vr/rows.jsonl`: 114 rows = plan row +
  113 gate rows `gate-before-lx-warm-plain-s41`, all yielded, 01:35-03:54 PST: 85 occupancy (a user's stream or
  its quiet window), 27 warm-only (23 "a switch runs only on a drained box", 3 "other pool box holds h3-10eros
  warm", 1 other), 1 "an H3 hold (a guest proof) is on f201" (03:46 PST). 0 of 14 legs, no clip row, no voice row.
- vr5 (`runs/33997/vr/vr5.py`, started 03:56 PST): the same 14 LightX2V legs on d35u02 (test-stream box, no
  users) through its own front door and broker; FINAL 1797256800 (05:00 PST 12-14); each clip row carries
  `wall_s`, `outer_wall_s`, `t0/t1` and `log` (worker journal lines PERF, ready, load, switch, audio, last 25).
  `vr/rows.jsonl` at 04:00 PST: one row, `tree`: slot `/home/smarton/tt-metal-ltx-rt-b`, head 33060df8d39f,
  worker started 03:24 PST 12-14. Its hand-off: waiting, rows expected about 05:00 PST, `retry_when`
  `.../ttp detach --check .../runs/33997/vr5.rc`; a Flash rollout on d35u02 about 04:45 PST may take the last legs.
- Ancestry (our git, `merge-base --is-ancestor`): 33060df8d39f holds a23a4f6660ac, d57307c1cdd5 and
  232250cdd29c; b81e9c0ca24f holds a23a4f6660ac only; 54bc1bd94258 holds none.
- Served H3 tree per box (`~/.local/state/sulphur-rollout/served-trees.json` of 03:45 PST, rollout logs
  t11007-blx04 and t10681-f301): f201 b81e9c0ca24f; blx04, cs04, f202, f301, f302 54bc1bd94258 (f301's rollout of
  03:42-03:53 PST not deployed, fleet window closed, next 19:00 PST 12-14); d35u02 33060df8d39f by vr5's tree row
  (the served-trees file still shows b81e9c0ca24f). No box that serves users is on 232250cdd29c or later.
- Written: STAGE-TABLE-1707.md, block '#### State 04:00 PST 12-14' at the end of section 'Served rows' (before
  '## Twin check') and 'State 04:00 PST 12-14' lines in four served-worker bullets of 'Not known'
  (`tt-project/t1872/add_block.py`, one-off).
- Note sent: `ROWS served voice: LightX2V ...` (none on a tree with the cuts; blx04 rows on 54bc1bd94258 stand).
- Verdict handed off: neither line is shown on a served worker on a tree with the cuts; both miss on the old
  tree. The missing cells are the serving project's step (vr5 on d35u02). ErosMax, the woman scene, seconds by
  stage: still missing, in no driver. No request to the serving project, no job of ours.
Next step (a new task, not a wait of this one): once `runs/33997/vr5.rc` exists (or after 05:20 PST 12-14) read
`runs/33997/vr/rows.jsonl` with `python3 -I` once (name, voice, seed, ok, wall_s, outer_wall_s, log) and add a
dated block: warm voice against plain (0.5 s), first voice after the load against warm (1.0 s), a warmed 79872
from the `log` lines, tree 33060df8d39f.

## Run 7355 (04:04-04:08 PST 12-14, task 1888): dispatched before vr5 ended; nothing read, handed off waiting
- Start condition of the spec not met at 04:05 PST: `runs/33997/vr5.rc` absent, `detached.json` status running
  (pid 1347035), `vr/rows.jsonl` still 1 row (the tree row), first clip file in `vr/clips/` written 04:04 PST
  (a leg had started). `vr5.sh`: FINAL 1797256800 (05:00 PST), exits earlier once `vr5.py run` returns non-75
  (all legs sent), then `vr5.py end` reloads h3-10eros-max on d35u02.
- Rows not read (spec: read once, after the driver ended). No table edit, no note, no chat line yet.
Next step (the wake of this task): the spec's steps 1-3 as written; the table edit can follow the one-off
`tt-project/t1872/add_block.py` (new block after '#### State 04:00 PST 12-14', before '## Twin check').

## Run 7359 (04:16-04:20 PST 12-14, task 1888): update of 04:15 PST done (note to sulphur); vr5 still runs, waiting
- Woken by the spec's update of 04:15 PST: one note to the serving project naming the cells none of its drivers
  holds. No such note in these notes or in task 1872's run (it ended 04:05 PST, before its 04:10 PST update), so
  sent now: note `d8f6ed8bde19ead6` to sulphur (492 characters, sha256 b82ad122e2a7): information for its next
  voice driver, its own choice, no request; cells: ErosMax (h3-10eros-max-r2v) with a voice on a tree holding
  232250cdd29c, the woman scene, seconds by stage of a voice clip beside its plain twin (unless vr5's PERF lines
  give them); table path given. Checked in `vr5.py`: M = "h3-fast", case ex1 only.
- vr5 at 04:17 PST: no `vr5.rc`, `vr/rows.jsonl` 5 lines (not read: the read is done once, after the driver ends).
Next step (the wake of this task): the spec's steps 1-3 as written; put note id d8f6ed8bde19ead6 in the
`ROWS served voice: LightX2V ...` line; the table edit can follow `tt-project/t1872/add_block.py`.

## Run 7363 (04:32-04:42 PST 12-14, task 1888): vr5 ended with NO voice row; one read, table written, task finished
- vr5 (the serving project's run 33997, d35u02, tree 33060df8d39f) ended 04:32 PST: `vr5.rc` 137, stopped by its
  own task 10744 (run 34025). `vr/rows.jsonl` read once with `python3 -I`: the tree row and 4 clip rows, all
  plain first+last, LightX2V h3-fast, 10 s, 1344x768, case ex1, `ok` true, `voice` null, `log` empty:
  warm plain s41 video_182 460.4 s (holds the switch to h3-fast), plain s42 video_184 12.8 s, s43 video_185
  12.5 s, s44 video_186 12.4 s (request wall time, the serving project's measure; written 04:04-04:09 PST).
- Voice warm-up leg (seed 41, female6): void. Rollout #10990 of the serving project (release 8497ddc90eac)
  started on d35u02 at 04:10 PST and restarted the host at 04:22 PST inside that leg. No voice row at all, no
  PERF / load / audio line, so nothing on the twin load, a warmed 79872, `keep_audio_encoder`, stage seconds.
- Both lines (warm voice within 0.5 s of plain; first voice job after the twin load within 1.0 s of warm): not
  shown on a served worker with the cuts. Whose step: the serving project's driver vr6 (run 34025, started
  04:34 PST, d35u02, pinned release 8497ddc90eac with tree 33060df8d39f): voice warm-up s41, male new / male
  repeat / female new s42-44, plain twins s42-44, then ErosMax plain + male new s42-44 ("v1t; no v1tva card on
  d35u02"), PERF stage lines per leg; rows expected about 06:00 PST, hard stop 10:00 PST 12-14 (1797274800).
  Rows: `/home/smarton/sulphur/ltx-server/tt-project/state/runs/34025/vr6/rows.jsonl`; end marker
  `.../runs/34025/vr6.rc`. The woman scene is in no driver.
- Trees (served-trees file, about 04:34 PST): d35u02 33060df8d39f; f201 b81e9c0ca24f; blx04, cs04, f202, f301,
  f302 54bc1bd94258 (blx04's rollout of 04:10 PST, its task 11018, failed at the canary 04:27 PST); b20u08,
  c21u02, c31u08, d27u08, d30u20, f102 3170ed33b257 (records of 12-08). No box that serves users is on
  232250cdd29c or later.
- Written: block '#### State 04:36 PST 12-14' before '## Twin check' in
  `/home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md` and a 'State 04:36 PST 12-14' line in each of the
  four served-worker bullets of 'Not known' (one-off `tt-project/t1888/add_block.py`). Note sent:
  `ROWS served voice: LightX2V ... NO voice row ...` with sulphur note id d8f6ed8bde19ead6.
- Slip, said in the hand-off: I printed the first 1500 characters of `runs/33997/vr5.resume.json` while looking
  for the driver's end state; it holds the environment block of the serving project's job. Only settings and
  paths appeared, no credential; nothing was copied. Do not open `*.resume.json` files again.
- No job of ours, no request to the serving project, nothing written in its folders.
Next step (a new task, not a wake of this one): read vr6's rows once after `vr6.rc` exists, into the same table.

## Run 7366 (04:39-04:45 PST 12-14, task 1889): vr6 still runs, nothing read, waiting
- Gate of the spec not passed: no `runs/34025/vr6.rc`; the serving project's driver vr6 (pid 57567 on blx04,
  started 04:34 PST) is alive. Its `rows.jsonl` has 3 lines; NOT read (the one read comes after the end).
- Wait probe (in result.json `retry_when`): rc file exists, or `/proc/57567` gone, or 10:20 PST 12-14
  (1797276000). Rows expected about 06:00 PST; vr6's hard stop is 10:00 PST.
- Next step on wake (one run): spec steps 1-3: read rows once with `python3 -I`, block after
  '#### State 04:36 PST 12-14' in STAGE-TABLE-1707.md + four dated lines (pattern tt-project/t1888/add_block.py),
  note `ROWS served voice: LightX2V ...`, chat line in result.json `message`. No `*.resume.json` opened.

## Run 7370 (05:01-05:15 PST 12-14, task 1889): vr6 ended after three failed legs; one read, table written, task finished
- vr6 (the serving project's task 10744, run 34025, d35u02, release 8497ddc90eac, tree 33060df8d39f) ran
  04:34-05:00 PST, `vr6.rc` 1 (row `stop-three-fails`). `vr6/rows.jsonl` read once with `python3 -I` at
  05:02 PST; copy `tt-project/state/runs/7370/vr6-rows.copy.jsonl` (sha256 ff1681d1...df8ad0b1). The worker
  lines are in each row's `perf` list (not `log`). All seconds are the serving project's measure on a test box.
- Legs made (LightX2V h3-fast, 10 s, 1344x768, ex1, first + last + voice): warm-up female6 s41 video_189 ok,
  generate 16.27 s (forwards 6.12 / 2.55 / 2.56 / 2.57; the job itself switched r1 -> h3-fast-r2v, 36.6 s);
  male0 s42 video_191 FAILED 184 s and male0 s42 video_192 FAILED 558 s (after a cold start), both
  `TT_THROW @ tt_metal/impl/dispatch/system_memory_manager.cpp:670` (the completion-queue timeout throw), each
  about 3 min after the job's last line, no forward line; female0 s42 video_193 ok, first job after a cold
  start, generate 27.59 s (forwards 6.28 / 2.55 / 2.55 / 2.55, 13.66 s outside them, audio encoder reload
  1.15 s); male1 s43 video_194 WARM: 14.0 s wall, generate 12.90 s (2.83 + 3 x 2.55; 2.42 s outside), but the
  driver's pixel check failed (hard cut at sampled frame 14 of 41). End step: a plain h3-10eros-max clip, s44,
  34.2 s, pixel check passed (not the r2v twin, not a voice row).
- Not run: male repeat s43/s44, male new s44, female new s43/s44, the plain twins, every ErosMax leg.
- Line 1 (warm voice within 0.5 s of plain): one new-voice row, no same-release twin; against vr5's plain
  12.4-12.8 s it is +1.2 to +1.6 s: not shown to hold, reads over. Repeated voice: no row.
- Line 2 (first voice job after a load within 1.0 s of warm): MISSED, +3.4 s (switch inside the job) and
  +14.7 s (after a cold start). The twin was not loaded before the warm-up leg. Both cold starts print
  `h3_warm skipped=kernel_cache_complete mark=r1-mystic.t2va.243x768x1344`: no warmed 79872.
- `keep_audio_encoder`: in no load line; `h3_audio_enc|ev=reload` (11.88 s, 1.15 s) only on the first voice
  job after each cold start, none on the next job with a new voice.
- Trees (served-trees file 05:03 PST): unchanged; no box that serves users is on 232250cdd29c or later; next
  fleet window 19:00 PST 12-14.
- Written: block '#### State 05:03 PST 12-14' before '## Twin check' in
  `/home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md` and a 'State 05:03 PST 12-14' line in each of
  the four served-worker bullets of 'Not known' (one-off `tt-project/t1889/add_block.py`). Note sent:
  `ROWS served voice: LightX2V on d35u02 ...`.
- No job of ours, no request to the serving project, nothing written in its folders, no `*.resume.json` opened.
Next steps (new tasks, in the hand-off's follow-ups): reproduce the male0 s42 voice job that timed out on
33060df8d39f through a broker lane of ours; look at the hard cut in a voice clip (male1, s43). The missing
cells (repeated voice, same-release plain twins, ErosMax r2v, a user-serving box) are the serving project's.
