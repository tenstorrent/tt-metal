# task #1122 notes (worker run 4098; times PST unless marked)

Read first. Order in force: the 23:17 PST 12-01 update (user msg 2334): only HyperFlow 8 forwards and LightX2V 4 forwards on base H3;
no 10Eros-Max, Turbo or Mystic clip is rendered, read or measured. Versions from one start noise: (e) tt-metal main ef845e9eb28a as it is,
(d) ltx-rt with every optimization of ours switched back, (a) ltx-rt as served; b and c only where a and d differ visibly.

## Where things are
- Result folder (the chat agent cuts its own crops from it): /home/smarton/fasth3/private/served-vs-dense/
  clips/ (mp4 + index.jsonl, one record a clip), pairs/, crops/ (8-frame sheets, crops/look/ = frame, next frame, diff x8, spread x8),
  strips/, measures/first.txt (the chat agent's first.py), RULE.txt (written before any clip; never rewritten), TABLE.txt, README.
- Raw job output: /home/smarton/fasth3/data/t1122/out/<label>/ (<clip>.json records; yuv removed after export).
- Tree of arms a-d: /home/smarton/fasth3/data/t1122/tree-9cf21b09f31b (python of the served commit 9cf21b09f31b, policy.py identical
  to served) on the t889 build (637749d9365e). Arm e: tt-project/worktrees/t1108-main at ef845e9eb28a.
- Scripts here: run1122.sh / run1122e.sh (job scripts), drive_t1122.py (arms: a none; b H3_SOL_ATTN=0; c b + MINIMAX_H3_LOWRES_STEPS=0;
  d c + load-time switches of label <model>.d; e main), chain1122.sh (one chain a label), seq1122.sh (starts the chains in order, at most
  3 of ours in the broker), early1122.sh/.py (notify the clip paths the minute they are exported), post1122.py (export, strips, crops,
  pairs), measure1122.sh (first.py on all clips, then table1122.py -> TABLE.txt).

## Jobs (blx04 broker, 600 s, preemptable)
| chain | label | job | what | state |
| j1 | hf | 092 | HyperFlow a/b/c, ex4 s42, ex1 s42, ex4 s43, 10 s text | done 23:10, exported, read |
| -  | turbo | 095 | 10Eros-Max Turbo | withdrawn by me 22:59 (never ran); out by user msg 2334 |
| j2 | hf.d | 096 | HyperFlow arm d, ex4/ex1 s42 10 s (+ optional s43, 6 s) | see below |
| j4 | lx | 103 | LightX2V a/b/c ex4/ex1 s42 10 s (+ optional) | queued 23:06 |
| j5 | lx.e | 105 | LightX2V on main, ex4/ex1 s42 10 s | queued 23:15 |
| j6 | hf.e | (seq1) | HyperFlow on main, ex4/ex1 s42 10 s | submit retried every 300 s until fewer than 3 of ours are in the broker |
| j7 | lx.d | (seq1) | LightX2V arm d | not yet submitted |
| j8 | hf | (seq1) | HyperFlow as served on the ex4 start frame seed 44 (token ex4s), 6 s text | not yet submitted |
| j9 | hf.d | (seq1) | HyperFlow arm d on the ex4 start frame seed 44 | not yet submitted |
The sequencer runs detached: `ttp detach seq1` (log and rc: tt-project/state/runs/4098/seq1.log, seq1.rc). Each chain writes
jN.state (job ids), jN.log, jN.exported (after its post), jN.done (rc at exit) here. A chain retries a refused submit 40 times, 300 s apart.

## Result so far (job 092, HyperFlow 10 s text 1344x768; an AI read stills, crops and difference panels; nobody watched motion)
- As served the 8 forwards ran LLdddsss: 2 low-res (latent 32x56), 3 dense, 3 Sol-Attn sparse (tau 1.0, dense steps 3, no sinks).
  b (H3_SOL_ATTN=0) LLdddddd, c (b + MINIMAX_H3_LOWRES_STEPS=0) dddddddd. Same start noise in all (video 3fde9827836fc7a0 seed 42,
  79fed4900cfd250f seed 43).
- On still texture arm a changes visibly more from frame to frame than arm b (the same picture), in 3 of 3 sets; b and c are as dark as
  each other in the difference panels. By RULE.txt: the served default shimmers where all dense does not.
- Sent: high notify with the finding and the setting (H3_SOL_ATTN=0 at the worker, or H3_SOL_DENSE_JOB=1 a request;
  MINIMAX_H3_LOWRES_STEPS=0 for arm c) at 23:28; note to sulphur d14a5f888c440445 (finding1.notify.txt, sulphur.note.txt here).
- Warm device seconds a clip, as the job log has them: a 14.8-14.9, b 17.1-17.5, c 20.2-20.9; d 30.8 (3.45 s a forward).

## Next steps
1. When a chain has exported (jN.exported): read crops/look/<set>-still-1.png and -still-2.png (arm rows a, b, c, d, e), then
   `bash measure1122.sh` (first.py + TABLE.txt), then `ttp notify` one line a pair, with attention mode, defaults still on, device seconds.
2. Step 3 of the update: if d shimmers and e does not, name the remaining ltx-rt differences by commit; if e shimmers too, say at once
   that the fault is in code main shares. Arm e counts only if its noise sha256 equals the served tree's (RULE.txt).
3. Still-camera cell (j8, j9): run /home/smarton/chat-run/tcrop.py (read only, -I, from data/t1122/tmp) on windows 1150,300,192 and
   0,270,192 with the hf ex4s clips beside /home/smarton/fasth3/private/fine-noise/main-vs-ltx-rt/clips/main-hf-ex4-s44.mp4.
4. Not built: the 448x256 4 s device twins of order o410 (my drivers have one size; the reference task's start noise is needed).
5. Hand-off: result.json `message` holds the full answer for the chat; `no_push`.

## State at 23:42 PST 12-01 (run 4098)
- Job 096 (j2, hf.d) ended exit 0: 6 clips, all dddddddd, exported; read: d looks like c (dark difference panels on still texture). Arm d notify queued (armd.notify.txt).
- j6 (hf.e, main): two submits refused by the lint's 3-jobs-a-task limit, third try submitted job 106 at 23:35 PST.
- Queue at 23:37 PST: 098 running (sulphur), 099, 100, then ours 103 (lx a/b/c), 105 (lx.e), 106 (hf.e), then task 1131's 107, 108.
- seq1 (detached, pid 2655374, log state/runs/4098/seq1.log) starts j7 (lx.d), j8 (hf ex4s s44 + 6 s), j9 (hf.d ex4s) as places free up; each chain exports and posts by itself.
- measures: `bash measure1122.sh` (first.py on all clips, then TABLE.txt). README = README.head + README.reading (rewrite README.reading, then cat).
## Next wake
1. Read crops/look sheets of the new sets (lx a/b/c, lx.e, hf.e); check e's noise sha256 equals a's (RULE.txt); rerun measure1122.sh.
2. Step 3 logic: d dark and e dark -> shimmer is Sol-Attn only; e shimmers -> say at once the fault is in code main shares.
3. Start-frame cell: tcrop.py windows 1150,300,192 and 0,270,192 beside main-hf-ex4-s44.mp4 and ltxrt-box-hf-ex4-s44.mp4 (fine-noise/main-vs-ltx-rt/clips).
4. Notify each reading; update README.reading; tp-commit; obligation progress o408, o379, o413; final result.json with `message`.

## State at 00:20 PST 12-02 (run 4113; the update of 23:50 PST 12-01, order o413)
- Shift pair (update item 1): arm `d12` in drive_t1122.py = arm d with `pipeline.video_shift = 12.0` set for that one request and put
  back after it (audio stays 3; the job loads LightX2V at 6/3). No code change of the tree, no extra model load. It is the third clip
  of chain j7 (label lx.d): `j7.plan` = ex4-10-f4-d-s42, ex1-10-f4-d-s42, ex4-10-f4-d12-s42 (chain1122.sh reads jN.plan when it
  exists). Clip `lx-ex4-10-f4-d12-s42`, set `lx-ex4-10-f4-s42`, pair `pairs/lx-ex4-10-f4-s42-d12-vs-d.mp4` (shift 12 left, 6 right).
  CPU check done (collect: 1 test; grids shift 6 = 1.0 0.94737 0.85714 0.66667 0.0, shift 12 = 1.0 0.97297 0.92308 0.8 0.0).
  j7 goes in behind 103, 105, 106 (seq1 waits until fewer than 3 of ours are queued).
- Records, not typing (update item 2): facts1122.py copies each clip's forwards as run, request switches, load switches, shifts,
  sigma grids, tree and "speed defaults still on" from out/<label>/renders.jsonl, setup.jsonl and run.log. post1122.py puts them in
  the index rows (`--reindex` refills old rows; old values kept where no record holds one), table1122.py and early1122.py print them.
  index.jsonl reindexed (15 rows), TABLE.txt rebuilt (15 rows).
- Watchers (detached, each notifies a clip's path once its marker exists): early lx-d (run 4098) and early-d12 (run 4113: log
  state/runs/4113/early-d12.log) for the shift pair.
- Broker at 00:14 PST: 100 (another project, 25 min) running; ours 103, 105, 106 queued next. Nothing new rendered since 23:42.
## Next wake (replaces the list above where they differ)
1. For each new jN.exported: read crops/look sheets, check e's noise sha256 equals a's, `bash measure1122.sh`, notify one line a pair.
2. Shift pair: check the d12 record's video_sigmas is the shift-12 grid and its noise sha256 equals the other LightX2V seed-42 ex4
   clips'; read the pair's temporal crops (same 256 px region in both); report the pair with my own line, no shimmer number as verdict.
3. Then as before: start-frame cell tcrop windows, README.reading, tp-commit, obligations, final result.json `message`.
## State at 01:50 PST 12-02 (run 4121; updates of 00:10, 00:25, 00:50 and 01:42 PST 12-02)
- Commits of this run: bb49fe3f0303, a56df1e50c77 (arms cp/dp, pairs -cp-vs-c and -dp-vs-d, table columns, arm a named 'tree
  defaults of served commit 9cf21b09f31b, before sulphur's switch', d12 labelled not the vendor's setting), fd54b0fd31d2 (watchers).
- Prompt-format arm (order of 00:25 PST): arms cp (= c + official format) and dp (= d + official format) in drive_t1122.py; the
  official text = guide line 19's start-frame instruction, a blank line, 'integrated_multimodal_description: [Shot 1] ' + the plain
  text (1370 chars for ex4). On HyperFlow in jobs 121 (cp beside c) and 122 (dp beside d); on LightX2V only dp beside d in job 120
  (LightX2V's one job left, so SDPA runs HiFi4 there).
- Plans: j7 (lx.d, job 120) ex4-10-d-s42, ex1-10-d-s42, ex4s-10-d-s44, ex4s-10-dp-s44, ex4-10-d12-s42 + optional 6 s and seed 43;
  j8 (hf, job 121) ex4s-10-a-s44, ex4s-10-c-s44, ex4s-10-cp-s44, ex4-6-a-s42, ex1-6-a-s42 + optional; j9 (hf.d, job 122)
  ex4s-10-d-s44, ex4s-10-dp-s44 + optional; j6 (hf.e, main) second job j6.2: ex1-10-e-s42 first (job 106 ran out of time: load
  427.5 s, one clip 61.9 s; one clip a main job fits, the start-frame clip on main does not and is named as left).
- Notifies: look-ex4.notify.txt (my look at the ex4 seed-42 sets) sent 01:38 PST. From now one notify a job as it ends:
  `arm1122.sh <chain> <label> <clips>` (text by arm1122.py from the chain's state file and index.jsonl), detached in run 4121 as
  arm-j7, arm-j8, arm-j9, arm-j6; `sub1122.sh j6 j6.2 "<what>"` (detached sub-j6) sends the main job's id and place once the chain
  has submitted it. A watcher started after its chain's export waits for the chain's NEXT job: then run arm1122.py by hand.
- The earlier per-clip watchers are retired: `early.retired` lists their argument lines and early1122.py exits before any notify
  for them (they are children of detached job seq1 of run 4098 and a hook refuses a kill by pid; `ttp detach --stop early-d12`
  stopped the shift-pair watcher of run 4113). seq1 (run 4098) still drives chains j6-j9: never stop it while they run.
- Orders o423 (msg 2377, 01:42 PST) and o425 (msg 2382, 02:02 PST); both texts reached this run cut at '[...]'. CHARTER.md line 78
  now holds the msg 2377 exception to the msg 2334 hold: variant clips may be rendered, read and measured for three things, the
  first being the check of the ErosMax file against its reference with 'the as-served and full-attention arms'. So the parked
  variant cells run now, behind the base models' jobs. Names by msg 2382: 'ErosMax', not 'Turbo' (table1122.py, arm1122.py; the
  clip label stays v1t / v1tm025, the file names). Base Sulphur 3 from Hugging Face is task #1140's, not mine.
- Variant chains (run 4121, detached `seqv` = seqv1122.sh; one variant job in the broker at a time, 600 s, preemptable):
  j10 (label v1t, /home/sulphur/models/v1/v1t.safetensors) = blx04 job 130, submitted 02:13 PST: ex4 seed 42, a and c, 6 and 8
  forwards, 10 s and 6 s; optional ex1, ex4s seed 44 and one b. Then j11 (label v1tm025, the file with Mystic 0.25 fused, 8
  forwards), started by seqv when j10's chain ends. Arm a for a variant = tree defaults + serving's per-request switches
  (drive_t1122.py served_env); arm c = full attention, no low-res first forwards. Arm e (main) does not exist: the pruned files do
  not load on main. Each chain has an arm watcher (one notify at its first export) and a sub watcher (job id and place).
  Sulphur's own commits (data, not re-checked): 67bad3cb6 (LightX2V and HyperFlow: no Sol-Attn, no low-res first steps), 7e38e3a3e
  (01:11 PST 12-02: ErosMax and Mystic render every forward with full attention), both in /home/smarton/sulphur/ltx-server.
- Read in run 4121 (README's START-FRAME CLIPS, 6 S TEXT CLIPS, LIGHTX2V ARM D AND D12, PROMPT FORMAT, RULED OUT, NOT CHECKED):
  hf start frame a = c bit-identical (latent dc81801d662e32f9; the tree runs start-frame requests over 158 frames all dense);
  c, cp, d, dp and task #1108's main clip of the same start noise look alike in the sign window at frames 0-7 and 121-128, and
  first.py's first-frames sharpness and luma rows are the same on main (measures/first-main-1108.txt): the user's three open
  points are on main too. LightX2V d, dp and main: frame 0 at 0.67-0.69 of frame 24's sharpness in all three.
  Notifies sent: look-hf-s44.notify.txt, look-lx-s44.notify.txt (02:19 PST; the harness counts linked task names, both ran a few
  characters over 2000 and are cut after a whole sentence: keep a notify under 1900 bytes).
- Detached `cpu1` (cpu1122.sh, run 4121): measure1122.sh (done), first.py on task #1108's main clips (done), tcrop sheets with
  main beside mine: crops/tcrop-hf-ex4s-10-f8-s44-with-main-*.jpg (two read) and crops/tcrop-lx-ex4s-10-f4-s44-with-main-*.jpg.
- Read 02:22 PST: crops/look/hf-ex1-10-f8-s43-still-1.png (job 121): a (LLdddsss) shows change over the wheel, the wheel arch,
  the mirror and the door lettering; b (LLdddddd), c and d (dddddddd) nearly black. HyperFlow text sets: 6 of 6 (README updated).
- Order o426 (user msg 2385, 02:22 PST update; text cut at '[...]'): full-steps baselines of the finetunes (Sulphur 3, ErosMax raw
  v1n, Mystic at 50 steps; alley seed 6 and hedgehog ex4 seed 44, four-way). Not in this task's plan: its clips are the low-step
  files. Nothing started for it here; said so in the hand-off. The four-way arms it names are drive_t1122.py a, c, d and
  run1122e.sh (main) for whoever takes it.
- Run 4121 handed off `waiting` at about 02:30 PST with jobs 128 (j6.2) and 130 (j10) in line and cpu1 still making the
  LightX2V with-main sheets.
## Next wake (replaces the lists above where they differ)
1. `ttp detach --list`; `cat j6.state j10.state j11.state`; each `arm.<chain>.notify.txt` here is the text a watcher sent. For a
   chain whose job ended with no notify: `python -I arm1122.py <chain> <label> <clips>` and send it (under 1900 bytes).
2. Job 128 (j6.2, HyperFlow on main): read crops/look/hf-ex1-10-f8-s42-*.png with arm e beside a-d; one notify with what I see.
3. Job 130 (j10, ErosMax file) and the j11 job (Mystic): check the records (noise sha equal inside a set; arm a's request switches
   and pattern_ran; arm c dddddd / dddddddd), read crops/look/v1t-*-still-*.png and v1tm025-*, `bash measure1122.sh`, one notify a
   job with what I see (a against c; no measure as verdict; nobody watched motion; say what is not checked). A chain that ended
   exit 7 submits one more job by itself (max 2 a chain).
4. Read crops/tcrop-lx-ex4s-10-f4-s44-with-main-*.jpg (main beside d and dp, first frames) and the hf w0_270 with-main sheets.
5. Check out/*/*.yuv is gone after each export; README.reading.new -> README.reading -> README (cat README.head README.reading);
   tp-commit; obligations o408, o379, o413, o423, o425 (progress every 2 h: last 02:22 PST, receipt when the folder is complete); result.json `message`.
## Start-picture fit: task #1108's main clips are no same-input twins of mine (found about 02:30 PST 12-02, run 4121)
- tt-project/t1108/drive_t1108.py line 328 hands main's pipeline /home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg
  (1920x1088); packing.py prepare_keyframe_image stretches a first picture to 1344x768 (x 0.700, y 0.706; same code on main
  ef845e9eb28a and on 9cf21b09f31b). My ex4s clips (drive_t1122.py line 188 asserts 1344x768) start from task #1109's
  frames/ex4-first.png: cover-cropped as serving does (ltx_server/h3.py cover_crop: scale 0.706, crop 6 px a side).
- Measured on frame 0 of the exports (phase correlation, 256 px windows, mine against main): dx -4 / 0 / +4 px at left / centre /
  right, dy 0, on lx-ex4s-10-f4-d-s44 against main-lx-ex4-s44 and on hf-ex4s-10-f8-c-s44 against main-hf-ex4-s44.
- Sharpness: main's sign window (tcrop, w1150_300_192) about 13% higher at frames 0-7 and 121-128 on both models; encoder settings
  equal by ffprobe. The two input pictures themselves: horizontal second-difference variance 24.40 (stretch) against 23.78 (cover),
  vertical 40.45 against 40.37, 64 px border left out: 2.5% and 0. (The whole-frame Laplacian variance 86.3 against 73.7 is a border
  effect: do not quote it.) So the fit explains the shift and at most a few of the 13 percent; the rest is open.
- To settle: main rendered from the 1344x768 file (the pipeline returns a canvas-size picture untouched). Not this task's job:
  drive_t1122e.py renders text clips only and main's load took 427 s of 600 in job 106. Follow-up in the hand-off; the lead matters
  to task #1131 (it reuses tt-project/t1108 for main and tt-project/t1109 for ltx-rt: the two fits) and task #1136.
- README: the reading and a NOT CHECKED line hold this. With-main sheets read: lx w1150_300 f0 only.

## Hand-off of run 4121 (02:45 PST 12-02)
- ltx-rt tip b6a097564b9a already has both base models on full attention by default (policy.py SOL_DEFAULT_ON lists only
  10eros-max; commits 81d383b479ef HyperFlow, e1d48ddcc360 LightX2V). No default-change follow-up is needed for them.
  README says so in the "Setting that clears it" lines.
- The wake waits for both job 128 (j6.2) and job 130 (j10.1), or 03:50 PST: one run reads both. The job-end facts notifies
  go out by themselves (arm1122.sh for j6; seqv1122.sh launches the ones for j10 and j11).
- After that wake: chain j10 may queue a second job and chain j11 (Mystic 0.25 file) follows; wait for seqv.rc
  (tt-project/state/runs/4121/seqv.rc) and read both in one run.
- Follow-up handed on: main rendered from the 1344x768 start picture (see the section above).

## Run 4142 (03:00 to 03:35 PST 12-02): jobs 128 and 130 read; job 137 (Mystic 0.25 file) in line
- Job 128 (j6.2, HyperFlow on main, ex1 seed 42) read: main's still windows are as quiet and sharp as c and d; a shows the
  change. Notify look-hf-main-ex1.notify.txt. README section HYPERFLOW ON MAIN, CAR SCENE.
- Job 130 (j10.1, ErosMax low-step file v1t) read: 10 s text arm a is arm c bit for bit (serving sends H3_SOL_DENSE_JOB=1 there);
  6 s arm a ran dddsss / dddsssss: a little more change on still parts in 2 of 4 sets (ex1 f6, ex4s f6 sign), none seen in the
  ex4 text sets. Notify look-v1t.notify.txt. README section EROSMAX LOW-STEP FILE.
- DRIVER FAULT, fixed in a888e71e17d0: drive_t1122.py `served_env` ignored the job kind, so clips/v1t-ex4s-10-f6-a-s44.mp4 (start
  frame) got the dense-job switch serving sends for text jobs only. The clip equals arm c and is NOT as served; the as-served
  cell (dddsss at 10 s start frame) is not rendered. facts1122.py `arm_a_fault` checks every arm a clip of a variant file
  against serving's switches by kind; table1122.py and arm1122.py take the arm label from it, so TABLE.txt marks the row and
  the job 137 facts notify cannot repeat the wrong label. The watcher's job 130 notify (arm.j10.notify.txt, 03:04 PST) called
  that clip 'as served': wrong; my 03:18 PST notify corrects it. Job 137 copies the driver at job start, so it has the fix.
- With-main sheets read: lx w0_270 f0, hf w0_270 f0, lx w1150_300 f121: no row stands out. Not read: both w0_270 f121
  sheets, hf w1150_300 f121.
- measure1122.sh rerun (detached `measure`, run 4142, rc 0): TABLE.txt 80 rows with the job 128 and 130 clips.
- ltx-rt tip 8b988449e157: SOL_DEFAULT_ON still lists 10eros-max up to 10 s (the tree default still runs Sol-Attn on the
  ErosMax file; sulphur's 7e38e3a3e sends full attention a request). A default change is a code task for the coordinator.
- blx04 line at 03:25 PST: 135 (another project) running, 136 (task #1124), then 137.
- Chain j12 queued at 03:30 PST (detached `seqw`, run 4142: seqw1122.sh; log and rc in state/runs/4142/): the as-served cell
  the driver fault left unrendered, as a NEW set at seed 45 so no kept record is touched: label v1t, plan
  ex4s-10-f6-a-s45,ex4s-10-f6-c-s45, optional ex4s-10-f8-a-s45,ex4s-10-f8-c-s45, at most 2 jobs. It waits for j11.done (or
  seqv.rc), then starts arm1122.sh, sub1122.sh and chain1122.sh as seqv1122.sh does. Expect arm a dddsss (dddsssss at 8) with no
  request switch, arm c full attention, noise sha equal in the set.

## Run 4151 (03:55 to 04:10 PST 12-02): the Mystic 0.25 file read
- Job 137 (chain j11) ended exit 0 at 03:53 PST; 13 clips exported (index.jsonl 93 rows). Records: noise sha equal inside every
  set; `arm_a_fault` empty on every arm a row (index rows have no `arm` key: take it from the clip name). a = c bit for bit
  (latent sha) on ex4 10 s (b too), ex1 10 s, ex4s 6 s, ex4s 10 s; only the two 6 s text sets ran dddsssss in arm a.
- Read (7 sheets): both still sheets of v1tm025-ex1-6 and v1tm025-ex4-6, still-1 of ex1-10, ex4-10, ex4s-10. Car scene 6 s:
  a has brighter outlines in the change panels (1.14 against 0.62, 1.22 against 0.66), flat panels dark in both; hedgehog 6 s:
  no difference seen. README section MYSTIC 0.25 FILE, NOT CHECKED, VARIANTS and JOBS lines written; notify sent
  (look-v1tm025.notify.txt, 1862 bytes).
- Read under the exception for user message 2377, part (1): 'checking that the 10Eros-Max model is correct ... the as-served
  and full-attention arms', taken to cover the served file with Mystic fused (the user's words: 'did you fix the sulphur
  variants the same way you fixed hyperflow?'). The hand-off says so.
- Found: clips/v1tm025-ex4-10-f8-a-s42.mp4 (the job's first clip) differs from b and c at equal latent and audio sha: 33 of
  243 decoded frames, PSNR 73 dB at the worst, 85 dB mean (ffmpeg psnr through fasth3-cpu). Not visible; cause not looked
  for. In README and NOT CHECKED.
- measure1122.sh rerun detached as `measure` (run 4151; rc in state/runs/4151/measure.rc): TABLE.txt gets job 137's rows
  when it ends.
- Chain j12: started 03:55 PST by seqw (run 4142); its submit was refused 3 times (8 FastH3 jobs already waited on blx04,
  at most 8), then went in at 04:06:33 PST as blx04 job 149, ninth in line at 04:07 PST (one job running, each at most
  600 s: it ends by about 05:48 PST at the worst). README lines on j12 name the job. `tt-device-mcp status -j 149`.
- Obligations: progress filed for o408, o379 and o413 at 04:05 PST. No receipt yet: the orders are fixes this task
  does not land, and a plain receipt can close an obligation (o364 closed on task 1098's receipt with the order not met).

## Next wake (replaces the lists above)
1. `tt-device-mcp status -j 149`; `cat j12.state`; `cat ../state/runs/4142/seqw.rc`; `cat ../state/runs/4151/measure.rc` (0: TABLE.txt has job 137's rows;
   `grep -c v1tm025 /home/smarton/fasth3/private/served-vs-dense/TABLE.txt`); arm.j12.notify.txt is the facts text the
   watcher sent.
2. j12's job ended: records of v1t-ex4s-10-f6-{a,c}-s45 (clips/index.jsonl): arm a forwards dddsss with no request switch,
   `arm_a_fault` empty, noise sha equal to arm c's. Read crops/look/v1t-ex4s-10-f6-s45-still-1.png and -still-2.png (and the
   f8 ones if the optional pair rendered); pair pairs/v1t-ex4s-10-f6-s45-c-vs-a.mp4. Then
   `ttp detach measure -- bash tt-project/t1122/measure1122.sh` (from the root), one notify under 1900 bytes, README
   (EROSMAX section: replace 'not rendered yet' and the j12 sentence; NOT CHECKED; VARIANTS; JOBS; edit README.reading.new,
   copy to README.reading, cat README.head README.reading > README).
3. j12 not ended: `ttp obligation progress o408` and `o379` with the state, hand off waiting on the same probe.
4. Final: out/*/*.yuv gone; tp-commit; for o408, o379 and o413 a receipt with `--milestone t1122-folder` (it leaves the obligation
   open: this task's part is the folder and the reading, not the fix; o423, o425, o426 are other tasks');
   result.json `message` with the whole answer (HyperFlow, LightX2V, ErosMax file, Mystic file; what clears it; ruled out;
   not checked; every job id), cells and cells_unrunnable, followups (main from the 1344x768 start picture; the ErosMax
   tree default is task #1125's).

## Run 4161 (05:09 PST 12-02): job 149 read, final hand-off
- blx04 job 149 (chain j12) ended 05:07 PST, exit 0, 199 s: 4 clips v1t-ex4s-10-f{6,8}-{a,c}-s45. Records (clips/index.jsonl):
  a ran dddsss and dddsssss with no request switch (attention log 'Sol-Attn (tau 1.13, dense steps 3 ...)'), c ran dddddd and
  dddddddd ('dense ring'); video noise e7c1a2edc4a92813 and audio noise 96b6b0cf895050e6 in all four; `arm_a_fault` empty.
- Read 05:09 to 05:11 PST: both still sheets at 6 and at 8 forwards, the 6-forward moving sheet, the 6-forward strips of a and c.
  By RULE.txt neither arm shimmers. 6 forwards: a little more fine change on the quills left of the face as served (listed 1.95
  against 1.70; still-2 1.77 against 1.71). 8 forwards: no difference (1.55 against 1.66; hand 2.03 against 1.65).
  Not read: the 8-forward moving sheet and strips.
- README: EROSMAX section (new item for job 149), NOT CHECKED, VARIANTS, JOBS; 333 lines. A wrong read time I had written
  ('05:15 to 05:25 PST') is set right to 05:09 to 05:11 PST (file times).
- Notify sent (queued until the run ends): tt-project/t1122/look-v1t-s45.notify.txt, 1632 bytes.
- Detached `measure` of this run (started 05:10 PST) adds job 149's 4 rows to TABLE.txt and measures/first.txt.
- Final hand-off written by this run: receipts with `--milestone t1122-folder` for o408, o379, o413. Nothing of this task is
  left running; no job of it is in blx04's line.
- Spec cells not run, with the reason given in the hand-off: hf-sinks-on (the 22:35 PST update's arm list a, b, c, d, e had no
  sinks-on arm), suspects-one-at-a-time and split-d (c and d look alike: the condition did not arise), sol-ladder (HyperFlow
  runs full attention by default on ltx-rt since 81d383b479ef; a sparse setting for 8 forwards is speed tuning, not this
  task's), turbo-mystic-d (the exception for user message 2377 covers the as-served and full-attention arms only).
- End of run 4161 (05:25 PST 12-02): the detached `measure` ended 05:21 PST with rc 0; TABLE.txt has 106 lines, job 149's 4 rows in;
  measures/first.txt has 97 rows (one a clip). Milestone receipts `t1122-folder` filed for o408, o379, o413 (they stay open).
  Removed from the data folder: my 7.4 G copy of the ltx-rt kernel cache (`jit`); kept: `jit-main` (2.6 G, for the follow-up on
  main from the 1344x768 start picture), `tree-9cf21b09f31b`, `frames/ex4-first.png`, `out/` (job records, no frames). The task is done.
