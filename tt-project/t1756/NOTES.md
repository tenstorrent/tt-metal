# t1756: ErosMax reference jobs with sound, the card's ref2va orthfix file against v1t (wide set)

## RULE LINES, written 03:46 PST 2026-12-13, before any clip of this task exists (rule of message id 1701; never rewritten)

Set: ErosMax reference jobs as served (6 forwards), 10 s 1344x768, seeds 42, 43, 44, same noise for both files.
Files: v1t (served, 40222982712 bytes) and the card's `10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix.safetensors`
(40222934056 bytes, sha256 de05ba91...9c3b). Combinations: man+male (voice A on the man's picture), man+female (voice B),
woman+female (voice B on the woman's picture), woman+male (voice A). Plus the reference clip with no sound per file,
picture and seed. 36 clips with a voice, 12 without.

(V) VOICE. Measure: task 1735's (ECAPA cosine of the spoken span to the voice given as reference; bar 0.68).
    On each of the four combinations the card file is at the bar on at least 2 of 3 seeds, or better than v1t by 0.10 or
    more in the three-seed mean; and on no combination worse than v1t by more than 0.05 in the mean.
(W) LINE. The spoken line is said in every clip with a voice: at least 10 of the line's 11 words found in order in the
    Whisper text (one word of room for the reader's own error, named where used). WER against the line and the count of
    extra words given for both files. The no-sound clips: the same numbers beside, not judged.
(P) PICTURE, on the same clips and on the no-sound clips, the card file against v1t of the same seed and arm, both read
    from the tree's own mp4 the same way (Y plane as stored). Lines of task 1712's RULE.txt that read on a reference job:
    P-A flicker of still areas: still-pixel flicker (the tree tool's still_flicker) and two fixed 192 px windows per
        picture, frames 24..last, each frame's mean step removed (window_flicker). Windows in 1344x768 units,
        man's picture: wl = 16,40,192,192 (the window with the city lights, top left), wr = 1120,470,192,192 (wall, right);
        woman's picture: wl = 16,100,192,192 (wall and door frame, left), wr = 1110,290,192,192 (the window, right).
        Holds on a seed when the card's value is at most 1.03 x v1t's. A seed over that still counts as level only when
        the card's value is at most 0.15 (the fixed threshold of line A) and the three-seed mean of that arm is at most
        1.03 x v1t's mean; it is named in the table. Else a miss.
    P-B1 luma: offset from the picture on still pixels at frames 0, 8, 24, 120 (picture_offsets): the card's offset
        within 2.0 grey levels of v1t's on every seed. The offsets themselves given for both.
    P-B2 sharpness: variance of the Laplacian as a share of the picture's at frames 0, 8, 24 (first_frames) and 120
        (picture_offsets): the card's not more than 10% under v1t's on every seed.
    P-B3 last frame against the last picture: read only if the route holds the last picture (v1t's last frame matches
        last.jpg at 32x18, r >= 0.9); then the card's mean luma offset within 2.0 grey levels of v1t's. Else: named as
        not read on this route.
    P-C background drift: the background-stability measure, the pair v1t (as dense) and the card file per seed: the
        three-seed mean of ratio_own at most 1.10 and static_frac not under 0.7 of v1t's. Where the tool says still
        camera (under 0.5 px a frame), P-A is the background line and C reads "still camera".
    P-D VBench imaging_quality and motion_smoothness through fasth3-score: the card's three-seed mean of an arm not
        below v1t's by more than v1t's own seed spread (max - min) of that arm.
    P-E stills read by the worker: frames 0, 8, 24, 120 and the last of the seed-44 clip of each arm, both files, with
        2x crops: a tile seam, band, colour shift, ghost or double subject, held frame or flash that the card file shows
        and v1t does not is a miss.
(S) SECONDS. total_s of the timed clips, the card file within 0.2 s of v1t in the mean, both from one job (per picture
    job; both jobs must hold). Beside it, apart: no-sound clips, the first clip of a voice in a process (new voice) and
    the later ones (same voice again), and the plain first+last twin of record (13.06 s) with the 0.5 s line.
(Q) SOUND'S OWN QUALITY, both files alike, reported: loudness (RMS dBFS), clipped share (|x| >= 0.999), noise floor
    (the quietest 10% of 50 ms frames, dBFS). A fault only the card file has (clipped share over 1%, or noise floor more
    than 6 dB over v1t's mean) counts as a miss for the hand-over.
Hand-over: only if V, W, P, S hold on all four combinations (and Q shows no card-only fault). A miss: no note to the
serving project; table, pairs and my recommendation.

## Plan (03:46 PST)
- Job count: 2 device jobs, one per picture, each at most 600 s preemptable (body 570 s), never 1200: about 16-20
  box-minutes on yyz2-d30u08. Each job: process 1 v1t, process 2 the card file, same plan and noise:
  `wanc-s42,anc-s42,anc-s43,anc-s44,va-s42,va-s43,va-s44,vb-s42,vb-s43,vb-s44` (9 timed clips a file).
  If a job cannot fit both processes it ends rc 7 and is sent again (at most 4 jobs, about 40 box-minutes); S then
  needs both files from one job, so a split pair is said so or rerun.
- Tree: ltx-rt tip 3dba04a274bc (the commit the spec names), my own hard-link copy on the box, on build
  a29b7b89691c (as task 1749; the tip's build key differs by a kernel commit only, kernels come from the tree).
- Reads on CPU off the project host at nice 19: voice and WER on yyz2-c31u02 (task 1735's folder and measure),
  picture lines on the box's host CPUs with the venv's PyAV (no ffmpeg binary there), VBench through fasth3-score.
- Added by the coordinator's update of 03:40 PST (message id 5224): the note to the serving project also carries
  the load cost (disk, host memory, seconds to switch v1t <-> card file), read from these jobs with no extra job;
  times told in chat: man's rows by about 05:15 PST, all rows and verdict by about 06:30 PST.

## Log
- 03:32-03:46 PST read-in (task 1749 scripts and notes, task 1712 RULE.txt, measure1735.py, the tree's measure tools,
  box state: lock free, READY, no HOLD or NOT-USABLE, both weight files and their cache leaves on the box, load 3.3).
- 03:57 PST: staged on yyz2-d30u08 (`stage1756.sh`, detached, rc 0): tree 3dba04a274bc 721 files match git, driver the same
  as task 1749's, 12 input files match. Scripts: job1756.sh (one picture a job, v1t process then card process, 10 clips each:
  1 warm + 3 no-sound + 3 voice A + 3 voice B), send1756.sh, fetch1756.sh (clips back outside the device lock),
  chain1756.sh (man, then woman; at most 2 jobs a picture). Next: gates, then
  `ttp detach --idle-ok "waits on the yyz2-d30u08 lock" t1756chain -- bash tt-project/t1756/chain1756.sh`.
- 04:17 PST: chain started 03:59 PST (detached t1756chain). Job man-1 (man's picture, both files, 9 timed clips each) ended
  rc 0 after 414 s on tree 3dba04a274bc; its send held the device lock 694 s because the sound arrays came back inside
  it at about 118 KiB/s, and the route to the box dropped at the end (man-v1t's small files and sound arrays not here yet).
  Changed for the next job: send1756.sh leaves the sound arrays on the box; post1756.sh (one shared hold: boxread1756.sh
  reads the picture rows on the box detached, small files and sound arrays come back with retries, then spk1756.sh on
  yyz2-c31u02); fetch1756.sh <pic> clips brings the mp4 files. The chain's woman job waits for the lock (task 1741 holds
  it shared); after it the chain itself calls post1756.sh woman. Started 04:17 PST: t1756post-man (detached).
  Ledger: 9915 (box folder), 9918 (yyz2-c31u02 folder). Table script: table1756.py <data dir> man woman --json out.
  Next: when `POST END man` is in $TTP_RUN_DIR/t1756post-man.log: table1756.py $D man, the ROWS note; then the clips
  (fetch1756.sh man clips, detached), VBench list (logs $D/vbench/<pic>-<file>-<name>.log), pairs, the woman's rows.
- 04:24 PST (correction: the line above headed 04:17 PST was written at about 04:14 PST). Both device jobs are done:
  man-1 rc 0 after 414 s (lock held 694 s: the sound arrays came back inside it, device idle about 4-5 min; fixed
  for the woman's job by --exclude wav/), woman-1 rc 0 after 398 s (lock 462 s). Each process: pytest rc 0, 14 rows,
  9 clips. Post step of the man's picture (t1756post-man) had its sound arrays at 04:21 PST and waits for the box read.
  Started 04:23 PST, detached: t1756after = after1756.sh (man's table to $D/table-man.md, the table of both to
  $D/table-rows.md, clips of both pictures, VBench lists through fasth3-score, $D/table-all.md and $D/verdict.json,
  last line `AFTER END` in $D/after.log). Probe: probe1756.sh <man|all> <run dir>.
  LOAD COST (order 5224; read from these jobs and the box, no extra job):
  * disk: the file 40.2 GB (40222934056 bytes) + its weight-cache leaf 39543 MiB = 41.5 GB (v1t's leaf: the same
    39543 MiB). A box that serves both needs 81.7 GB more than today (file + leaf).
  * host memory: the worker with the card file loaded (woman-card process, pid 2074462, 141 s old at 04:18:00 PST)
    VmHWM 5.91 GB, VmRSS 5.5 GB, plus 33 GiB of huge pages (HugetlbPages 34603008 kB); the same class as a v1t
    worker (one transformer on the device at a time, never both). Page cache: a warm load reads the 41.5 GB leaf
    from page cache; the box has 593.6 GB RAM, about 472 GB cached, so both leaves stayed warm.
  * switch: these jobs RELOAD, they do not swap: a fresh process per file. man-card: create_s 14.57 s (the card's
    transformer leaf 4.69 s with the leaf in page cache, text encoder 7.47 s, VAE decoder 1.28 s, audio decoder 0.5 s),
    then warm rungs 26.0 s. A swap inside a live worker was not run (no job for it in this task's plan).
  SERVING KEY (read only, /home/smarton/sulphur/ltx-server): no key picks a weight file per job kind for ErosMax.
  config.build_worker_env (ltx_server/config.py:2383-2420) sets H3_TRANSFORMER_FILE = h3_eros_v1_file(root, mode) =
  <root>/models/v1/<h3.EROS_V1_FILES[mode]> (h3.py:161-173); reference jobs go to the twin mode h3-10eros-max-r2v
  (H3_TASK=ref2va); both twins map to v1t.safetensors. The place for the card file: the h3-10eros-max-r2v entry of
  EROS_V1_FILES. Today the move between the twins is hotswap.h3_task_swap (hotswap.py:781, transformer stays on the
  device); with another file it becomes h3_dit_swap (hotswap.py:1236) or a worker respawn (worker.py:6814, 7403).
  Precedent: old 10Eros had a per-task file (EROS_R2V_FILES, H3_EROS_R2V, h3.py:126-128, 1109-1117).
  CARD (https://huggingface.co/TenStrip/10Eros-Max, as read in tt-project/t1749/RESULTS.md): no sentence names a
  file for reference jobs with sound; only the file list and the commit message "Add ErosMax v1 Ref2VA Orthfix BF16
  checkpoint (#102)". Card settings: "Samples LCM/simple, 8-12 steps with 10% VSA sparsity or 13% SLA sparsity on all
  blocks with start at 0.2", "Using an upscale pass ... is still optimal", "First pass MP resolution around 0.4-0.6",
  "No cache or spectrum if doing reference", "The 8 step turbo covers 6-12 steps". Not stated: CFG, sigmas, reference
  length, transcript, voice tag, what orthfix means. We run 6 forwards as served, one pass at 1344x768 (reason: as
  served; the card's 8-12 steps and upscale pass are open arms, not run here). No official repo or paper is cited.
  NEXT (a wake): 1. `tail -n 5 $D/after.log`; read $D/table-man.md (fix table1756.py if it tripped), check r0 of each
  clip and $D/read/sheets-man, write `ttp note "ROWS voice card file wide: ..."` (told for 05:15 PST). 2. When
  `AFTER END`: $D/table-all.md and verdict.json; pairs (ffmpeg hstack through fasth3-cpu on blx04, pattern
  tt-project/t1712/measureA1712.sh, v1t left, card right, labelled, 1280 px, with sound) under
  /home/smarton/fasth3/private/voice-ref/cardfile/ with the per-seed table; verdict per combination; if every line
  holds, the note to sulphur in the same turn (under 1000 characters, [Authored by AI]) with the load cost above.
- 04:26 PST: (the line above was written at 04:22 PST; t1756after started 04:21 PST.) Handed off `waiting` on
  `bash tt-project/t1756/probe1756.sh man <run 6925 dir>` (passes once after.log has `table man rc`). The after step
  of run 6925 keeps running detached: its rc file is tt-project/state/runs/6925/t1756after.rc; the later wait is
  `probe1756.sh all <run 6925 dir>`. Orders: 5224 changed this task (load cost in the note to the serving project,
  the two due times); its points 1 and 2, and orders o720 and o724, are other tasks' and changed nothing here.
- 04:24 PST: first read of the man's picture rows (table1756.py runs clean on real data; voice rows still open,
  the speaker measure runs on yyz2-c31u02). PICTURE LINES MISS on the man's picture, with and without sound:
  22 measured misses. P-B2 sharpness card/v1t lowest 0.82 (no sound), 0.86 (voice A), 0.88 (voice B), at frames 24
  and 120, f8 once; P-B1 luma at frame 120 card darker than v1t by 2.4 to 5.1 grey levels on 5 of 9 clips; P-A
  flicker over 1.03 x v1t's on seed 43 (still flicker no sound 2.10 against 1.52) while seeds 42/44 are mostly
  lower than v1t's; P-C voice A ratio_own mean 1.185 (line 1.10; seed 44 1.47). Frame 0 r 0.999 on all 18 clips,
  last frame r 1.00 both. Seconds: card 13.34 s against v1t 13.70 s (v1t ran first, with host load1 at 112: say
  so); no sound 13.24 against 13.24. By the rule a missed line means NO note to sulphur: table, pairs and a
  recommendation instead (the woman's picture and VBench may still change the weight of it, not the rule).
- 04:31 PST (run 6940): ROWS note sent (`ROWS voice card file wide:`). 04:32:40 PST chain end, ran man and woman,
  failed none. Box-hours of both jobs are on record (694 s and 462 s of lock, 04:09 and 04:19 PST).
- 04:36 PST: the woman's rows (table-rows.md from line 52, verdict-rows.json), seeds 42/43/44:
  woman-female card 0.680/0.698/0.654 (mean 0.678, 2 of 3 at 0.68) against v1t 0.517/0.502/0.451 (mean 0.490,
  0 of 3): V holds. woman-male card 0.082/0.110/0.116 against v1t 0.047/0.002/0.064: neither takes the voice,
  V misses. Words 11 of 11 in every voiced clip of both files (W holds). Seconds, all timed clips: card 13.31 s,
  v1t 13.27 s, +0.04 s (host load 10.7 / 5.9: the clean seconds read; the man's -0.36 s was load on v1t). Card with
  the same voice again 13.34 s, +0.28 s over the 13.06 s twin. Picture: NO measured miss on the woman's picture
  (still flicker card lower on all 9 clips, lowest sharpness ratio 0.978, worst luma +1.30, background ratio_own
  means 0.959 / 1.074 / 0.989, static share alike). Sound: no card-only fault (card quieter by 1 to 3 dB, lower
  noise floor, clipped 0). All three seed-44 sheets of the woman's picture viewed: no seam, band, colour shift,
  ghost, held frame or flash in either file; first and last frame alike; the card's file not softer to the eye.
- VERDICT DIRECTION (VBench P-D still open): V holds on man-male and woman-female (same gender: card 5 of 6 clips
  at the bar, v1t 1 of 6), misses on man-female and woman-male (cross gender: neither file takes the voice, card
  not worse). W, S hold on all four; Q no card-only fault. P misses on the man's picture (22 measured misses, moving
  camera), holds so far on the woman's. By the rule: NO note to sulphur; table, pairs and a recommendation.
- 04:37 PST: pairs step started detached in run 6940 (`t1756pairs`, pairs1756.sh): waits for `clips <pic> rc` in
  after.log, then 18 pairs under /home/smarton/fasth3/private/voice-ref/cardfile/pairs/ (v1t left, card right,
  1280 px, each plays twice: v1t's sound, then the card file's), `PAIRS END made=18 bad=0` in
  tt-project/state/runs/6940/t1756pairs.log. Clip fetch began about 04:34 PST (about 0.6 min a clip, 36 clips).
- NEXT STEP at the wake: `tail -n 6 /home/smarton/fasth3/data/voice-cardfile/after.log` (AFTER END), read
  table-all.md and verdict.json (P-D rows), check PAIRS END, look at frames of two pairs, write
  /home/smarton/fasth3/private/voice-ref/cardfile/README.md (per-seed table, list of pairs), then result.json
  (done; message for the chat; no note to sulphur while a line misses; recommendation and follow-ups).
- RUN 6949 (05:08-05:20 PST 12-13, wake by the update of 05:05 PST): the route to yyz2-d30u08 dropped 04:44-04:55 PST
  and cut the copy of the man's card-file clips (2 of 9 here, one partial), so the man's VBench list ended rc 75 with
  no row (no scoring host answered) and t1756pairs ended `PAIRS END made=10 bad=8` (9 woman pairs and man-anc-s42 made).
  t1756after (run 6925, pid 238900) was alive: the woman's 18 clips on yyz2-c31u02 since 05:00 PST, 8
  motion_smoothness parts running beside task 1740's CPU reference render (host load 47), no part done by 05:15 PST.
  Restarted for the missing files only, both detached in run 6949:
  1. `t1756redo` (redo1756.sh, pid 1427431): the man's clips again (rsync takes only missing or partial files), the 8
     missing pairs, then after AFTER END the man's VBench list on the default route (scores only lines left), the
     table, `REDO END frc= src=` in after.log.
  2. `t1756vbman` (vbman1756.sh, pid 1992182): the man's VBench rows on the route's fallback host yyz2-c21u08 (load 4
     on 64 CPUs, parity passed, `fasth3-score-bean up` usable) beside the woman's list, so both end near 06:00 PST
     instead of 06:40; then waits for REDO END, builds table-all.md and verdict.json again, `VBMAN END src= table rc`.
  Guard note: since harness 0.2.2258 the rule check refuses a command whose text holds the shell's name (upstream
  note 8a1a5d3add7d4f23): scripts are called by their path (redo1756.sh and vbman1756.sh are executable).
  Viewed two stills of pair woman-vb-s43 (4 s, 9.5 s): labels, both halves, 1280x366, 20.35 s, sound stream; no fault.
- NEXT STEP at the wake (retry_when: `ttp detach --check tt-project/state/runs/6949/t1756vbman.rc`):
  1. `grep -E 'redo:|vbman:' /home/smarton/fasth3/data/voice-cardfile/after.log` (REDO END frc=0, VBMAN END src=0;
     18 VB rows a picture). A list with lines left: run `tt-project/harness/bin/fasth3-score --list <list>` again
     detached (it resumes), never by hand on blx04.
  2. `ls /home/smarton/fasth3/private/voice-ref/cardfile/pairs/*.mp4 | wc -l` = 18; view a still of man-va-s44.
  3. Read the P-D rows of table-all.md and verdict.json; README.md = readme-head.md + table-all.md into
     /home/smarton/fasth3/private/voice-ref/cardfile/README.md.
  4. Fill the «VB» marks and the recommendation branch of message-draft.md, write result.json (done; `message` is the
     chat answer; no note to sulphur while a line misses). Send `RATE: voice card file <HH:MM PST>` if past 06:30 PST.

## RUN 6958 (06:01-06:20 PST 2026-12-13): all rows in, verdict, hand-off done

- Jobs: `REDO END frc=0 src=0` (05:47 PST), `VBMAN END src=0 table rc 0`, 18 VB rows a picture (06:01 PST). 18 pairs.
  Nothing of this task still runs.
- P-D (VBench, card / v1t means; anc, va, vb): man imaging 0.6825/0.6751, 0.6824/0.6851 (card 0.0027 lower, v1t's
  seed spread 0.0176), 0.6826/0.6773; man motion smoothness 0.9942/0.9933, 0.9941/0.9929, 0.9940/0.9935. Woman imaging
  0.7540/0.7511, 0.7542/0.7503, 0.7551/0.7517; woman motion smoothness 0.9967/0.9967, 0.9967/0.9966, 0.9968/0.9968.
  P-D holds on both pictures.
- P-E, man's picture: viewed read/sheets-man/{anc,va,vb}-s44.jpg (frames 0, 8, 24, 120, last; 2x crops). No seam, band,
  colour shift, ghost, held frame or flash in either file; frame 0 and the last frame alike; at frames 8, 24 and 120
  the card's file has the man in another pose and the camera closer, not softer or darker to the eye.
- Verdict by the rule lines: V holds on man-male and woman-female, misses on man-female and woman-male (neither file);
  W, S hold on all four; Q no card-only fault; P holds on the woman's picture, misses on the man's (22 fixed-frame
  misses; P-D and P-E hold there). A line missed: NO note to sulphur (spec step 6).
- Recommendation in the answer: the file for ErosMax reference jobs with sound anyway (voice 5 of 6 against 1 of 6
  same-gender clips at 0.68, +0.04 s, VBench level, stills clean), with a second moving-camera picture for the
  frame-120 luma and the limit that the voice must fit the person in the picture.
- Written: /home/smarton/fasth3/private/voice-ref/cardfile/README.md (readme-head.md + verdict + table-all.md);
  message-draft.md is the final `message`; handover-draft.md is the note to sulphur, NOT sent (goes only on the owner's
  or the owner's agent's yes; a follow-up of the hand-off carries it). The stale pairs/err.log of the route drop
  (04:51 PST) moved to /home/smarton/fasth3/data/voice-cardfile/pairs-err-0451pst.log.
- NEXT STEP: none in this task. Follow-ups in result.json of run 6958: the note on a yes; a second moving-camera
  picture; the card's own settings and the swap seconds inside a live worker.
