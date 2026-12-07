# Task 1448 notes (fast ErosMax stream recipe: softening and grain; face scene + hedgehog)

Times are PST (host clock is UTC: always `TZ=America/Los_Angeles date '+%H:%M %Z'` before writing one).
Read caps (spec of 12:21 PST 12-07): never print a whole table, log or json; at most 2 images a run, each at most
1600 px wide; one step per run; once a run's context has been compacted, hand off `waiting` naming the next step.

## State at 12:58 PST 12-07 (run 5300, handed off waiting on blx04 job 641)

Spec of 12:21 PST 12-07 (steps: rule-face, scene, job, rows-face, chained, sulphur-note). Done so far:
- `ROWS stream-recipe serving`, `ROWS stream-recipe table` 1/3-3/3 (run 5274); table
  /home/smarton/fasth3/private/fast-vs-full/headturn/b/ROWS-stream-recipe.txt. Do not redo.
- Step 1 (rule-face): 'FACE SCENE' lines in /home/smarton/fasth3/private/fast-vs-full/RULE-headturn.txt since 12:23 PST
  (sha256 f2fc495fd42559cc...). F1 cheek, F2 mouth (arm/S >= 0.95 at each of frames 8/24/48/120, two-seed means),
  FG grain <= 1.10 of S in the cheek window, FC saturation 0.99-1.01 of S, T <= 8.0 s. 'FACE WINDOWS' (cheek, mouth,
  eyes; x,y,w,h on 1344x768) is still to be appended, from the start picture, before any arm's face clip is opened.
- Hedgehog half: blx04 job 634 ended clean at 12:37 PST (350 s, 19 clips under
  /home/smarton/fasth3/data/t1448/out/srv/srv-ex4fl-10-<token>.{json,yuv}). Device seconds (first clip of an arm
  left out): 3+2 `f3r2-2e` 8.55; 4+1 `f4r1-2e` 7.33; 3+1 at denoise 0.2 `f3r1-al` 6.75; 2+2 `f2r2-2e` 7.86 (its first
  8.08); one pass of 3 `f3-eu` 7.88; 1+2 `f1r2-2e` 7.25; 3+1 control 6.64. The read step (post1448.sh split) writes
  /home/smarton/fasth3/private/fast-vs-full/headturn/j1/ (ROWS.txt, rows.json, dip.txt, grain.txt,
  crops/eyes-s<seed>.jpg, crops/fur-s<seed>.jpg, diff/, log/post.log) and then `seq-split.done`.
- Step 2 (scene), note `SCENE fast-stream face` posted 12:42 PST: no close-up face clip of our own is on disk, so the
  face job renders one text clip first, `fat-10-f8r3-2p-s44` (web recipe 8+3 LCM; prompt `fa` in
  /home/smarton/fasth3/data/t1448/cases.json), and the driver (`face_pictures`) makes
  /home/smarton/fasth3/data/t1448/out/srv/fa-first.png (least blurred of frames 24-120) and fa-last.png (of the last
  25), with fa-pictures.json naming the frames. Driver case `fa`; run1448.sh reads the task's own cases file.
- Step 3 (job): chain `face` (detached as face1448 in run 5300 with SEQ_POST=0: no read step after it), blx04 job 641
  submitted 12:42 PST behind 5 jobs. Plan tt-project/t1448/plan-face.txt (text clip, then S `f4-eu`, F `f3r1-2e`,
  2+2, 3+2, 4+1, `f3r1-al`, each seed 44 then 42), optional opt-face.txt (one pass of 3 on 44/42, then seed 43 of
  S, F, 4+1, al, 2+2, 3+2). Marker `seq-face.done`; probe `probe1448.sh face`. chain1448.sh: at most 2 jobs for the
  chain, CAP=3 for the task (1 used by split): raise CAP before the chained test of step 5.
- Hedgehog rows of job 634 read (read step ended 12:51 PST) and posted 12:55 PST as `ROWS fast-stream hedgehog`
  1/3-3/3 (interim). Table /home/smarton/fasth3/private/fast-vs-full/headturn/j1/ROWS.txt; crops j1/crops (the eyes
  sheet of seed 44 was looked at); raw exports j1/clips. The 19 lossless hedgehog clips are deleted (data folder
  66M). Means over seeds 42/43/44, device s | eye dip (line H -14.4 %) | flicker fur/sign/leaves | grain /S |
  saturation /S:
  S 10.18 | -11.4 | 1.073/0.547/0.397 | 1.000 | 1.00;  F 6.67 | -21.0 | 1.170/0.453/0.387 | 1.083 | 1.03-1.05;
  X 2+2 7.86 | -19.2 | 1.020/0.377/0.297 | 1.083 | 1.03-1.04;  A 3+2 8.55 | -20.5 | 1.163/0.383/0.297 | 1.091 |
  1.03-1.05;  B 4+1 7.33 | -21.7 | 1.150/0.447/0.390 | 1.106 | 1.03-1.06;  L 3+1 at 0.2 6.76 | -21.2 |
  1.180/0.450/0.403 | 1.063 | 1.03-1.05;  Y 1+2 7.25 | -14.8 | 1.143/0.383/0.293 | 0.957 | 1.03-1.05 (crops: it
  repaints the eyes);  R one pass of 3 7.89 | -15.4 (s42 -20.6, s43 -10.2, s44 -15.4) | 1.073/0.530/0.400 | 0.994 |
  0.99.
  Reading: no two-pass split brings the eyes back (the softness comes from the 2/3-size pass and its upscale); R is
  the one arm inside 8.0 s whose eyes, grain and colour are like S (misses line H by 1.0 on the number, sharp in the
  crops; sign flicker like S; fur detail at frame 8 11 % under S). R is in the face job only as the first two
  optional clips (`fafl-10-f3-eu-s44`, `-s42`): if job 641 did not render them, a second job for them is allowed.
- Update of 12:28 PST answered in the note of 12:40 PST: run 5274's redirect of sulphur's h3.py went to
  /tmp/h3_1448.txt (removed at 12:38 PST); nothing was written under /home/smarton/sulphur.
- Slip already reported: job 634 was admitted at 12:17 PST while flash job 632 was still queued.

## State at 13:25 PST 12-07 (run 5310, handed off waiting on the CPU read of the face clips)

- Job 641 ended clean 13:14 PST: the text clip and 20 first+last face clips (S, F, X 2+2, A 3+2, B 4+1, L 3+1 at 0.2
  on seeds 44/42/43; R one pass of 3 on 44/42) under /home/smarton/fasth3/data/t1448/out/srv (srv-fafl-10-*.yuv, 7.5G).
- fa-first.png looked at (picture 1 of run 5310): a close-up of a woman's face, pores, freckles, folds beside the mouth.
  'FACE WINDOWS' appended to the rule file 13:19 PST before any face clip was opened (sha256 a45e8d16eb6a...):
  cheek 740,405,170,160 (F1, FG); mouth 490,600,330,140 (F2); eyes 370,270,440,110 and wall 1180,420,140,192 (listed).
  Pass lines on the means of seeds 44 and 42; seed 43 and the three-seed means are listed beside.
- Device seconds (render_s of each clip, /home/smarton/fasth3/data/t1448/face-seconds.txt): S 16.62/9.74/9.70;
  F 10.56/6.56/7.53; X 8.09/7.79/7.79; A 8.42/8.50/8.43; B 7.67/7.48/13.89; L 6.66/6.55/6.90; R 7.80/7.81 (seeds
  44/42/43 in render order 44, 42, then the optional 43s). Two seed-43 clips are slow for a reason outside the arm:
  F s43's first small forward took 1.75 s (0.80 else: the arm switch after S), B s43's second small forward 7.24 s
  (0.63 else; no cache miss). By the rule's letter (mean of the clips after the first) B reads 10.69 s: quote it with
  7.48 (seed 42) and the hedgehog's 7.33 beside. Reconcile (F s42): steps 0.80+0.64+0.63+2.30 = 4.37 (the refine's
  2.30 holds the 0.31 s upscale) + encoder 0.34 + picture encode 0.28 + audio 0.37 + decode 1.10 = 6.46 of 6.56,
  0.10 s between stages.
- CPU read running detached from run 5310: `postface1448.sh` (post1448.sh with the face windows, then the two-seed
  tables) and `afterface1448.sh` (eye summary, digest, four crop sheets). Folder
  R=/home/smarton/fasth3/private/fast-vs-full/headturn/face: ROWS-s44-42.txt, ROWS-all-seeds.txt, digest.txt (one
  line per arm: cheek and mouth /S at 8/24/48/120 with hold/MISS, G, C, wall grain, residue), eyes-s44-42.txt,
  eyes-all-seeds.txt, sheets/main-s44.jpg, main-s42.jpg (start, S, F, R, X), rest-s44.jpg, rest-s42.jpg (start, S, A,
  B, L): each 1584 px wide, 3x, eye and mouth corner at frames 24 and 120, cheek at 120, crops follow the feature.
  Markers R/postface.done, R/afterface.done. Host load was 70 (about 50 s a clip).

## State at 13:45 PST 12-07 (run 5318: step 4 done, handed off done)

- The CPU read ended clean 13:33 PST (0 FAILED). Rule file unchanged (sha256 a45e8d16eb6a...).
- Face rule rows, means of seeds 44 and 42 against S (digest.txt): no arm holds. Every two-pass split misses grain
  FG (F 1.17, X 1.27, A 1.23, B 1.19, L 1.17 against 1.10); F, X, A, L miss mouth F2 at one frame (0.87, 0.66,
  0.89, 0.84), B misses cheek F1 at frame 8 (0.943), A misses T (8.46 s). R (one pass of 3, 7.81 s) holds FG (1.00),
  FC and F2 (0.96-0.98) and misses F1 at frame 8 only (0.927; 1.01/0.98/1.00 after). Saturation: every arm 0.99-1.00
  of S; S itself 2-3 % over the start picture.
- Eyes /S (mean of frames 8-242): F 1.06, X 1.09, A 1.07, B 1.07, L 1.04, R 1.00: no arm softer than S on a face.
- Crops (main-s44.jpg and main-s42.jpg looked at; rest-* by a subagent): eyes equal at frame 120; pores of the start
  picture mostly gone in every arm, S included; two-pass cheeks a little mottled on seed 44; no repainting; the
  mouth-window misses follow the mouth being open or shut (two-pass arms move differently from S, R like S).
- Notes `ROWS fast-stream face` 1/3-3/3 posted 13:38 PST (part 1 twice by mistake, part 2 21 characters over the
  cap: slip note posted). Obligation progress recorded.
- The 21 lossless clips are deleted (the text clip got a raw export first: face/clips/srv-fat-10-f8r3-2p-s44-raw.mp4);
  /home/smarton/fasth3/data/t1448 is 122M; the read folder is 894M (diff videos 730M).
- Step 5 by the rule: no arm holds on both scenes, so no chained test and no note to sulphur; rows posted, the
  coordinator decides. Follow-up offered in the hand-off: the chained test of R beside F and S.

## Next steps, in order

None in this task unless the coordinator orders the chained test: driver tokens `fafl-10-<arm>-s44-c1` to `-c4`
(the last picture stays fa-last.png), 12 clips for R (`f3-eu`), F (`f3r1-2e`), S (`f4-eu`) in one job; raise CAP in
chain1448.sh first; post1448.sh skips `-c[1-4]` clips, so the joins need their own read (frames 240-242 of clip n
against frames 0-2 of clip n+1: luma step, detail step, a 3x crop row).

## Facts worth keeping

- Tree ltx-rt 74d30a3909cd (copy /home/smarton/fasth3/data/t1422/tree-74d30a3909cd), build e73131f2687c, label
  `srv`, weights v1t; same as 1422's, so its S and F hedgehog clips stand.
- Reference rows (1422, hedgehog): S dip -11.4 % at 10.2 s; F -21.0 % at 6.7 s, flicker fur/sign/leaves
  1.170/0.453/0.387, kept background 0.757, grain 1.083 of S, saturation 3-5 % over S.
- Job 634 timing: 350 s for load + 19 clips; the first two-pass first+last clip cold 89.5 s.
- Timing (1422 job 454): full forward 1.885 s, small 0.635 s, the refine's first forward 2.31 s, fixed stages
  2.41 s, load 84 s, first cold clip about 70 s. Estimates: 3+2 8.6 s (over 8.0), 4+1 7.3 s, 2+2 7.9-8.05 s,
  3+1 at 0.2 6.7 s, one pass of 3 7.9-8.0 s.
- Refine start sigma: (1 refine, 0.3) 0.719; (1, 0.2) 0.533; (2, 0.3) 0.861, 0.536; (2, 0.2) 0.618, 0.347.
  Pre-read on 1351's clips: the eye dip follows the refine's start sigma (0.53-0.80: about -19.5 %; 0.875:
  -15.7 %; 0.975: -11.5 %), the colour gain shrinks with it, single-forward grain grows with it.
- Serving (sulphur note 6abe49cff5ac7b2e): all five Beanfield stream boxes have LTX_H3_STREAM_TWO_PASS=1; the
  h3-10eros-max stream gets the fast 3+1; export on those clips is hqdn3d then unsharp 5:5:0.5 luma. The
  sharpening and the pinned frame 0 are sulphur's (its tasks 9519-9521); the colour gain is task 1449's.
- User order o590 (msg 3834, VBench pull request 68772) reached this task because it answers the chat: it touches
  no step here (this task runs no VBench); nothing was changed for it.
