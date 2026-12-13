# Task 1764 notes (adapter v1.2 against v1.3: card, the move, scene 2 with 5 s)

## State at 07:53 PST 12-13 (run 6980)
- Part 1 done. Block: tt-project/t1764/ROWS-adapter-card.txt. `ROWS adapter card:` note written 07:52 PST.
- Sent to the serving project at 07:52 PST as replies on its note 94062a9a6b1a3695:
  a163a2c08dea3044 (authors), a0857a2864ad50d6 (the move), a0c3fcd22964a9b0 (what v1.2 loses).
  Texts: r1.txt, r2.txt, r3.txt here.
- Order o759 (message 5301): this task is an owner. `ttp obligation progress o759` after each commit;
  `ttp obligation receipt o759` once both blocks are out.
- Part 2 not started: no scene named, no rule line, no device job.

## Part 1 findings in one paragraph
The authors say nothing on what v1.3 changed. The served adapter moved from v1.0 to v1.3 on 11-14 13:19 PST
(the serving project's commit 003f3933c, its task #4052), on one blx04 A/B where v1.3 beat v1.2 on audio hiss
on one prompt. 11-07 is only the v1.3 file's time on blx04. Brightness and flicker were not measured then.

## Part 2 plan (next step)
1. Read tt-project/state/runs/6972/result.json, t1757/NOTES.md from line 60, job1757.sh, both1757.sh,
   chain1757.sh, rd1757.sh; t1712's plan and scene names.
2. Pick the second still-camera start picture (not the hedgehog ex4 prompt); add one dated line to
   tt-project/t1757/RULE.txt naming the scene and the 5 s length before any clip; tp-commit.
3. `df` on /mnt/raid/smarton/fasth3-c21u08 (80 G free or no start), `ttp machines change list yyz2-c21u08`,
   `ttp occupancy`, lock probe.
4. At most 4 device jobs, each 600 s or less (body 570 s) under `ttp lock yyz2-c21u08`:
   cold v1.2 fold (label t1757v12cold-served), then both arms 10 s seeds 42, 43 and 5 s seeds 42, 43.
5. Reads (A at crf 17 and 23, B1, B2, B3, seconds, D through fasth3-score), pairs under
   /home/smarton/fasth3/private/adapter-v12/scene2/, rows under /home/smarton/fasth3/data/adapter-v12-scene2/.
6. Remove the v1.2 cache entry I built, close my ledger entries, tp-commit --check, receipt, result.json.

## Part 2 set-up, state at 07:57 PST (3rd compaction; nothing on the box yet)
- No df, no ledger read, no lock, no rule line, no device job so far.
- Driver: tt-project/t1712/drive1712.py line 149 TOKEN takes scenes ex4|mo|sc1 only, frames 107|124|243|362,
  seeds 42-48; one start picture a job (T1205_FRAME, line 111, opened at 1018); line 244 asserts mo and sc1 are
  text alone; prompts from T1205_CASES[scene]["video_prompt"]. A new picture scene needs my own driver copy
  (one more scene token), my own cases file and T1205_FRAME on my picture. Task 1762 did the same for text
  scenes (drive1762.py, cases1762.json, job1762.sh).
- Job: <lane>/t1757/job1757.sh flash <tag> <seconds> <label> "<plan>" <env file> lightx2v; label t1757v12* picks
  v1.2; env lines 270-274 set T1205_CASES=$T/in/cases.json and T1205_FRAME=$T/in/frames/ex4-first.png.
  Cold job: label t1757v12cold-served with served-3dba04a274bc-a29b7b89691c-build.env (T1588_BUILD=1), 513 s.
  both1757.sh <tag> <plan> <env file> [570] [v13,v12]. 5 s = n124 (last frame 123; frame 120 exists).
- Scene: the as-served rows used only the hedgehog picture. Candidates with 1344x768 pictures on blx04:
  data/t772/key_first.png, data/t1065/frames/*-first.png, data/t1115/frames/lx-ex2-f4-first.png (frame grabs of
  our own clips). Choose a still-camera one, name it with the reason in the dated rule line.
- Job budget (at most 4): 1 cold v1.2 fold; 2 both arms 10 s seeds 42, 43; 3 both arms 5 s seeds 42, 43; 4 spare.
- Disk bar: 80 G free on the lane before a start (64 G at 07:09 PST after the fold was removed).
- Next: ledger list + df + lane pictures in one ssh under the cpu lock; RATE note; choose scene; rule line.

## State at 08:04 PST (after the 4th compaction)
- Coordinator update 08:00 PST: (a) box: if the cold job would wait over 10 min on yyz2-c21u08, part 2 may run
  on yyz2-d30u08 (stage there at most 15 min, v1.2 file from Hugging Face, sha256 checked, ledger entry, 80 G
  free); one note `BOX: <box> <why>`. (b) 5 s pairs stay. (c) hiss: high-frequency share of the sound, v1.2
  beside v1.3, on task 1757's 12 clips and my scene-2 clips, by the serving project's 11-14 measure
  (ltx-server commit 003f3933c or /home/smarton/sulphur/ab/h3fast-compare-1114, read only), CPU only,
  note `ROWS adapter hiss:` and a reply on thread 94062a9a6b1a3695; behind `ROWS adapter scene2:`.
- Scene decided: token `ow` = the owl in front of the FreshMart shop. Start picture
  /home/smarton/fasth3/data/t1065/frames/c1-s42-first.png (1344x768, sha256 0222438c75f667bd...), last
  picture c1-s42-last.png (unused in mode a). Prompt: tt-project/t1065/cases.json case "1" with the camera
  sentence replaced by a locked-off wording. Why: the hedgehog is excluded, the alley and the yak pictures
  have a moving camera, ex2 and ex6 are reference-sheet cases, task 1762's st1-st3 are text only.
- Kit (not written yet), all in tt-project/t1764/: drive1764.py = t1712/drive1712.py with TOKEN scene group
  `(ex4|mo|sc1|ow)`, staged as <lane>/t1764/drive1712.py; cases1764.json; job1764.sh = t1757/job1757.sh with
  line 50 `P=$T/t1764`, line 264 also `t1764v12*`, lines 270-271 cases and pictures from $P; both1764.sh =
  both1757.sh with job1764.sh and labels t1764$a-served. Tree and env files stay task 1757's.
- Jobs (at most 4): 1 = cold v1.2 fold, label t1764v12cold-served, env served-3dba04a274bc-a29b7b89691c-build.env,
  plan `wlows-n243-f4-a-s42,lows-n243-f4-a-s42`; 2 = both arms, plan
  `wlows-n243-f4-a-s42,lows-n243-f4-a-s42,lows-n243-f4-a-s43,wlows-n124-f4-a-s42,lows-n124-f4-a-s42,lows-n124-f4-a-s43`.
- Not done yet: df on the lane, the dated line in t1757/RULE.txt, the kit, staging, ledger entry, any job,
  the BOX note, the hiss read. 0 of 4 device jobs used.
- Box state 08:03 PST: yyz2-c21u08 held by task 1740 (t1740-lenb), 0 waiting; yyz2-d30u08 held by task 1763.

## 08:20 PST 12-13: state after compaction 5 (run 6980)
- Kit as written and committed: drive1764.py, job1764.sh, both1764.sh, cases1764.json (commit 509eca742786, with the dated
  scene-2 line in t1757/RULE.txt), send1764.sh, chain1764.sh, look1764.sh, rd1764.sh (this commit).
- Ledger on yyz2-c21u08: 9952 (folder $T/t1764, 3 d) and 9953 (the v1.2 fold I would build, 8 h). 9953: no fold built yet.
- BOX note about 08:12 PST: stay on yyz2-c21u08.
- Chain t1764chain (started 08:06 PST) ENDED rc 3 at 08:07 PST: `ROOM: under 80 G free on the lane (63 G): the cold job is
  not started` (chain/cold-1-nojob.log). Kit, pictures, env files, tree COMMIT read back whole. 0 of 4 device jobs used.
  ROOM note written 08:12 PST.
- Detached look t1764look (read only: df, cache list, du of our lane folder, old .yuv by folder, where t1757's sound is):
  log tt-project/state/runs/6980/t1764look.log; it waits on the box lock (task 1740's device job held it at 08:12).
- Hiss measure FOUND: /home/smarton/sulphur/ltx-server/tt-project/state/runs/12852/audio_stats.py lines 24-26:
  mono mean of L and R, Hann window over the whole clip, one rfft, power above 8000 Hz over all power, in percent
  (field hf_above8k_pct); sound decoded by ffmpeg from the mp4 at its own rate (32000 Hz). Peak dBFS and L/R corr beside it.
- Task 1757's clips on blx04 (data/adapter-v12/enc, private/adapter-v12/pairs) have NO sound track. The driver keeps
  frames/<clip>.audio.npy and <clip>.mp4 (tree exporter) on the lane under $T/t1757/out/<label>/: the hiss read runs there.
- first1757.py (line A) reads two fixed 192 px windows: (1150,300) "static text" and (0,270) "leaves": hedgehog names;
  on the owl picture say what is there.
- rd1764.sh = rd1757.sh with my labels/clips/pictures; tools stay $T/t1757/rd; work dir $T/t1764/rdw.
- NEXT: read t1764look.log -> decide room (ask nothing; options: wait for room, free FastH3's own stale frames by the
  removal rule, or yyz2-d30u08 per the 08:00 update); write hiss1764.py and run it on the lane CPUs (detached, --cpu lock);
  RATE note due 08:42 PST.

## 08:25 PST 12-13: state after compaction 7 (run 6980)
- Orders since the last block: coordinator update 08:13 PST (owner's agent, message 5314, order o772): (1) fair detail
  read (same contrast on both arms before the ratio; raw beside matched; frames 8, 24, 120; subject and still window;
  on task 1757's 12 clips and on scene 2) -> note `ROWS adapter detail:`; (2) hiss read of v1.2 on today's tree from
  the 12 clips and scene 2 -> `ROWS adapter hiss:`, band and method named; (3) no sparse-attention test of v1.3;
  (4) both sent on thread 94062a9a6b1a3695 in the same turn; device jobs first; `RATE: adapter detail+hiss <time>`.
- Rule: the fair-detail and hiss method line is appended to tt-project/t1757/RULE.txt (dated, before any read).
- Hiss measure = ltx-server run 12852 audio_stats.py: power above 8 kHz / all power, whole-clip Hann FFT of the L+R mean.
- Lane (look job 08:20 PST): 62 G free; 21.7 G of .yuv older than 3 h under t1712/out, t1700/out, t1693/out (tasks
  1712, 1739, 1700, 1693 all done). send1764.sh now calls room1764.sh (lane side) when under 80 G, then reads df again.
  After it runs: ledger entry for the removal (count and GB from the chain's cold log line FRAMES-FREED), undo "none".
- Scripts: hiss1764.py, detail1764.py (lane venv: scipy, PIL, PyAV), reads-lane1764.sh hedgehog|owl (lane),
  reads1764.sh (blx04 side, under ttp lock --cpu), room1764.sh, after1764.sh <chain rc file> (rd1764.sh all, copies
  to /home/smarton/fasth3/data/adapter-v12-scene2 and /home/smarton/fasth3/private/adapter-v12/scene2, then reads owl).
- Owl windows: subject 404,296,176,176 (face), still 600,8,384,112 (sign letters). first.py's windows on the owl
  picture hold the car's rear windows (1150,300) and the shop's left edge (0,270): name them so in line A.
- Detached jobs (run folder tt-project/state/runs/6980): t1764chain2 (device chain), t1764reads (hedgehog hiss and
  detail), t1764after (reads of scene 2 behind the chain). 0 of 4 device jobs used at 08:25 PST.
- Next: read t1764reads.log -> ROWS adapter hiss / detail notes + replies on the thread; ledger entry for the frames;
  when t1764after ends: look at pairs and stills, FIRST and ROWS adapter scene2, line D through fasth3-score --list;
  at the end remove the v1.2 fold (ledger 9953) and write result.json.

## state at the hand-off of run 6980 (08:34 PST 12-13), 8th compaction: waiting

- Detached jobs (run folder tt-project/state/runs/6980), all started about 08:26 PST, all waiting on the yyz2-c21u08
  lock (task 1762's device job held it since 08:25 PST):
  - t1764chain2 (.log/.rc): chain1764.sh, cold send (stages the kit, room step room1764.sh, then the v1.2 cold job),
    then the two-arm job. Per send logs in tt-project/t1764/chain/. rc 0 both done, 3 staging or room, 75 box held.
  - t1764reads: `ttp lock --cpu --timeout 1800 yyz2-c21u08 -- tt-project/t1764/reads1764.sh hedgehog`: hiss and
    fair detail of task 1757's 12 clips on the lane. Lines HISS, TABLE, TABLEF in t1764reads.log.
  - t1764after: after1764.sh on the chain's rc: scene-2 reads (rd1764.sh all), copies to
    /home/smarton/fasth3/data/adapter-v12-scene2 and /home/smarton/fasth3/private/adapter-v12/scene2, then the owl
    hiss and detail read (reads-owl.txt in the data folder).
- Coordinator update of 08:27 PST: (1) BOX note written at 08:31 PST: stay on yyz2-c21u08, room by the send's own
  step; if it leaves under 80 G (ROOM line, chain rc 3): move part 2 to yyz2-d30u08 (tree and v1.3 cache of tasks
  1741, 1761 to be checked there; v1.2 file pulled from Hugging Face on the box, no token; task 1763's job first;
  own ledger entry). (2) The reads cannot run on the project host: its copies (data/adapter-v12/enc, 12 clips; pairs,
  6 at 1280x732) are video only, no sound track; said in the `update:` note. (3) RATE notes: detail+hiss 09:15 PST,
  scene2 10:15 PST.
- Ledger: #9952 (folder t1764, 3 d), #9953 (the v1.2 fold, 8 h), #9959 (frame removal, written before it ran: give
  the real count from the FRAMES-FREED line of chain/cold-1.log in a note).
- Next, on the wake (t1764reads.rc exists):
  1. t1764reads.log: `ROWS adapter hiss:` (band: power above 8 kHz over all power, one Hann FFT over the whole clip,
     mean of the channels, the mp4's own track and rate, PyAV; tree 3dba04a274bc; v1.2 beside v1.3 per clip) and
     `ROWS adapter detail:` (raw beside matched, frames 8, 24, 120, subject and still window; how much of task 1321's
     19-32 % was contrast); each also as `ttp note --reply 94062a9a6b1a3695` (at most 1000 characters,
     [Authored by AI]) in the same turn. `ttp obligation progress o759`.
  2. Then wait on t1764after.rc: look at pairs, difference videos and stills (frames 24, 120) before any number;
     `FIRST: adapter scene2`, `ROWS adapter scene2:` and thread replies; line D: fasth3-score --list, detached.
  3. End: remove the v1.2 fold on the lane (removal rule), close #9953, `tp-commit --check`, final `message`
     (card block of ROWS-adapter-card.txt plus scene 2, hiss, detail; no AI tag), cells scene2-10s, scene2-5s,
     `ttp obligation receipt o759`.
- 08:33 PST: t1764reads2 (reads-again1764.sh) waits for t1764reads.rc; if that read's lock wait ran out (1800 s from
  08:26 PST) it runs the read once more with a 3600 s lock wait. The wake's check is t1764reads2.rc; the rows are in
  whichever of t1764reads.log and t1764reads2.log has the line `READS-END hedgehog`.
- tt-project/t1764/chain/chain.log is tracked and the detached chain writes to it: commit it on the wake (tp-commit).

## Run 6994 (12-13, from 08:40 PST), state at 08:55 PST

Done in this run
- `ROWS adapter hiss:` and `ROWS adapter detail:` notes (hedgehog clips of task 1757) and their replies on the sulphur
  thread 94062a9a6b1a3695: hiss f7d675f0bf870ebf, detail 06e9caed73922bb3. Table: `/home/smarton/fasth3/data/adapter-v12-scene2/hedgehog-table.txt`
  (made by `table1764.py <run 6980>/t1764reads.log`); crops `/home/smarton/fasth3/data/adapter-v12-scene2/crops-hedgehog/`.
  - hiss (share above 8 kHz, v1.3 / v1.2): start picture s42 0.82 / 2.10 %, s43 0.88 / 1.22, s44 1.36 / 1.44; first+last
    s42 0.67 / 1.40, s43 0.98 / 1.35, s44 0.96 / 1.12; mean 0.95 against 1.44 % (1.5x; 6x on 11-14).
  - fair detail (v1.2 over v1.3 less 1, raw -> same contrast): whole frame hair -17 -> -12 %, edge -13 -> -8 %; still sign
    text hair -18 -> -8 %, edge -15 -> -6 %. Fur window not usable (the hedgehog moves).
- o779 (message 5326, task 1770's order): acked, nothing changes here.
- o759 progress filed at 08:50 PST.

Device jobs (2 sent of 4 before this block; cap 4)
- Job 2 (`ab` send 1, 08:40 PST) FAILED rc 6 after 134 s: `RuntimeError: audio CCL is not prepared for this decoder/shape;
  warm before capture` (chain/ab-1.log line 732). Cause: one process cannot change the clip length (the audio decoder's
  trace of the first length is live; vocoder_ltx.py:497 of tree 3dba04a274bc). Left: v1.3 10 s clips s42, s43.
- Fix: `seq1764.sh` (one process per arm and length), step `ab2` of `send1764.sh`, `chain1764.sh ab2`.
  Items: v12 10 s (w, s42, s43), v13 5 s (w, s42, s43), v12 5 s (w, s42, s43). ab2-1 = job 3, ab2-2 = job 4 (only on rc 7).
- Launched 08:50 PST: `t1764chain3` (rc file `tt-project/state/runs/6994/t1764chain3.rc`), waits on the box lock behind
  task 1758; `t1764after2` (rc file `.../6994/t1764after2.rc`) runs `after1764.sh` once the chain's rc is 0: reads on the
  lane, copies to `/home/smarton/fasth3/private/adapter-v12/scene2` and `/home/smarton/fasth3/data/adapter-v12-scene2`,
  then `reads-owl.txt` there.

Exact next step
1. `ttp detach --check tt-project/state/runs/6994/t1764after2.rc` (and the chain's). Chain rc other than 0: read
   `tt-project/t1764/chain/ab2-*.log` (first error line, last 20 lines); at most 4 `.sent` files in `chain/`.
2. Look at the pairs, difference videos and stills under private/adapter-v12/scene2 before any number.
3. Notes `FIRST: adapter scene2` (first B1 row), `ROWS adapter scene2:`, the owl hiss and detail rows
   (`table1764.py /home/smarton/fasth3/data/adapter-v12-scene2/reads-owl.txt`), replies on the sulphur thread.
   Line A's windows on the owl picture hold the car's rear windows (1150,300) and the shop's left edge (0,270).
   Seconds: the 10 s pair is split over jobs 2 (v1.3) and 3 (v1.2); the 5 s pair is in one job.
4. Line D: `fasth3-score --list`, detached.
5. End: remove the v1.2 fold on the lane, close ledger entries 9953, 9959 (9952 when the folder goes), tp-commit --check,
   result.json with `message`, `cells`, `no_push`; `ttp obligation receipt o759`.

08:54 PST: job 3 (ab2 send 1) started 08:51:22 PST on the lane (item 1: v1.2 10 s). `t1764commit` (detached) commits
chain.log and the ab2 logs when the chain ends. Line D list is written: `/home/smarton/fasth3/data/adapter-v12-scene2/vb/list.txt`
(8 clips, the encodes `enc/<label>-<clip>.mp4` that after1764.sh copies; check the names, then
`ttp detach vb1764 --idle-ok "waits on the scoring host" -- tt-project/harness/bin/fasth3-score --list <that file>`).
rd1764.sh has not run on the lane yet (first run is t1764after2): on `RD ... failed` lines read `<lane>/t1764/rdw/rd-*.log`.
Hand-off of run 6994: waiting on `ttp detach --check tt-project/state/runs/6994/t1764after2.rc`.

## Run 7001, state at 09:30 PST
Done and sent: `FIRST: adapter scene2`, `ROWS adapter scene2:` (ROWS-adapter-scene2.txt), `ROWS adapter scene2 D:`
(ROWS-adapter-scene2-D.txt; 8 of 8 scored, vb/ logs), owl hiss and fair detail, `ROWS adapter scene2 console:`
(ROWS-adapter-scene2-console.txt). Thread 94062a9a6b1a3695 replies to the serving project: r4.txt ff6b2ed2f0bbec30,
r5.txt 0a49d49c6ad99d97, r6.txt 975765a802406f3e, r7.txt 37e033f9deacfa0d (the Console row; rows only).
Coordinator update 09:22 PST: scene-2 rows are in chat c3897f6, do not repost; step 1 (thread note) was done before it;
step 2 (Console) done: console1764.py rendered ttc-lx-ows-a-s42 / -s43 (about 21 s each), consoleread1764.sh read them
(console/read.txt; windows with the true last frame in console/win243.txt, WIN1764_N=243). Console brightens: bright end
+7.34 / +7.80 at the last frame, wall +3.61 / +5.72 against the picture.
Lane: v1.2 fold removed (63G, ledger 9953 closed). Open: ledger 9959 (frames freed, 73 files 27.5 GB, undo none) and
9952 (lane folder t1764). Raw clips with sound are only on the lane (out/t1764v1{2,3}-served/*lows*.mp4); the local
encodes carry no sound. Copy job cp1764b (detached, shared lock) waits behind 3 device jobs in the lane's queue.
Device jobs used: 3 of 4. Next: clean1764.sh (detached: copy, check sha256, remove the lane folder, close 9952),
close 9959, box-hours rows, tp-commit, obligation o759 receipt, result.json (status done, message, cells, no_push).

## Run 7001, state at 09:36 PST (hand-off)
Ledger 9959 closed. Obligation o759 receipt recorded. Box-hours rows were added by chain1764.sh itself.
Detached job clean1764 (tt-project/state/runs/7001/clean1764.log, .rc; scripts clean1764.sh and rmlane1764.sh) waits
on the lane's shared lock (5 ahead at 09:34 PST). It copies the 8 raw clips with sound to
/home/smarton/fasth3/data/adapter-v12-scene2/lane-t1764/, checks their sha256, removes
/mnt/raid/smarton/fasth3-c21u08/t1764 after its checks, closes ledger 9952 and writes a note with the outcome.
If it stops before the removal (CLEAN-STOP in its log), 9952 stays open to 12-16 08:06 PST with its undo.
Nothing else is left: result.json of run 7001 is the hand-off (status done).
