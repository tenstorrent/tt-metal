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

## Next steps, in order

1. Step 4 (one run, at most 2 pictures looked at):
   a. Hedgehog rows are read and posted (above): do not re-read the table; grep one line if a number is needed.
   b. Face: check `cat tt-project/t1448/seq-face.done`, `tail -3 tt-project/t1448/face.results`, and the list of
      face records (`ls /home/smarton/fasth3/data/t1448/out/srv/srv-fafl-*.json`). Look at fa-first.png (1344 px wide:
      picture 1 of 2). If it is no close-up face with skin texture and mouth lines, say so in the note and change the
      prompt; else append 'FACE WINDOWS' (cheek, mouth, eyes) to the rule file and record its sha256.
   c. Run the read step for the face: post1448.sh with the face settings in the environment (see its header):
      PAT='srv-fafl-10-*' R=/home/smarton/fasth3/private/fast-vs-full/headturn/face
      FIRST=/home/smarton/fasth3/data/t1448/out/srv/fa-first.png PIC=<the same file>
      WINS='cheek=x,y,w,h mouth=x,y,w,h' EYES=x,y,w,h HEDGE=0 FLABEL=F GB=<a grain folder under R> REF=- EZOOM=3; grain1448.py has the hedgehog's windows fixed
      (FUR, SIGN, LEAVES, EYES): give it the cheek window. Detached (`ttp detach`), about 35 s a clip.
   d. Look at one 3x crops picture (eyes and mouth beside the start picture; picture 2 of 2), then the note
      `ROWS fast-stream face` (at most 3 parts under 1,100 characters; table path; `du -sh
      /home/smarton/fasth3/data/t1448`; the gap, reconcile and model-card lines; saturation rows for task 1449).
   e. Delete the measured lossless frames (each path literal, after looking at the list).
2. Step 5: an arm that holds on both scenes gets the chained test (driver tokens `...-c1` to `-c4`; for the face the
   last picture stays fa-last.png) beside F and S, then its keys to sulphur (`ttp note --to sulphur`, ends with
   [Authored by AI]). None holds: rows only, the coordinator decides.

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
