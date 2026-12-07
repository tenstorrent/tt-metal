# Task 1448 notes (fast ErosMax stream recipe: softening and grain; face scene + hedgehog)

Times are PST (host clock is UTC: always `TZ=America/Los_Angeles date '+%H:%M %Z'` before writing one).
Read caps (spec of 12:21 PST 12-07): never print a whole table, log or json; at most 2 images a run, each at most
1600 px wide; one step per run; once a run's context has been compacted, hand off `waiting` naming the next step.

## State at 12:29 PST 12-07 (run 5285)

Spec was replaced at 12:21 PST 12-07 (steps: rule-face, scene, job, rows-face, chained, sulphur-note). Done so far:
- `ROWS stream-recipe serving`, `ROWS stream-recipe table` 1/3-3/3 (run 5274, 11:25-11:46 PST); table
  /home/smarton/fasth3/private/fast-vs-full/headturn/b/ROWS-stream-recipe.txt. Do not redo.
- Step 1 (rule-face): 'FACE SCENE' lines appended to /home/smarton/fasth3/private/fast-vs-full/RULE-headturn.txt
  at 12:23 PST (sha256 f2fc495fd42559cc..., in RULE-headturn.face.sha256). Lines F1 cheek, F2 mouth (arm/S >= 0.95
  at each of frames 8/24/48/120, two-seed means), FG grain <= 1.10 of S in the cheek window, FC saturation
  0.99-1.01 of S, T <= 8.0 s. The cheek and mouth windows are still to be appended as 'FACE WINDOWS' once the
  start picture exists and before any rendered face clip is opened.
- blx04 job 634 (chain `split`, detached as split1448, submitted 12:17 PST, before the spec changed): the hedgehog
  (ex4 first+last, 10 s, seeds 44/42/43, same noise as 1422's S and F) with A = 3+2 (`f3r2-2e`), B = 4+1
  (`f4r1-2e`), L = 3+1 at refine denoise 0.2 (`f3r1-al`), X = 2+2 (`f2r2-2e`), R = one pass of 3 (`f3-eu`), then
  if time is left a 3+1 control and Y = 1+2. It covers step 3's "hedgehog for the new arms" on three seeds.
  Clips: /home/smarton/fasth3/data/t1448/out/srv/srv-<token>.{json,yuv} (0.376 G per yuv).
  Slip to report in the hand-off: 634 was admitted at 12:17 PST while flash job 632 was still queued (the rule
  then said to submit none while a flash job waits; the broker is first-in first-out, 632 ran first; the wait for
  flash jobs was lifted at 12:21 PST). The guard added for it in blx04-submit.sh was removed at 12:31 PST.
- `seq1448.sh` runs after the chain: `post1448.sh split` (CPU read step) and writes `seq-split.done`.
  Results: /home/smarton/fasth3/private/fast-vs-full/headturn/j1/ (ROWS.txt, rows.json, dip.txt, grain.txt,
  crops/eyes-s<seed>.jpg, crops/fur-s<seed>.jpg, diff/<clip>-diff.mp4, log/post.log, log/err.log).
  `probe1448.sh` exits 0 once `seq-split.done` exists.
- post1448.sh was tested at 12:28 PST on 1422's S and F clips of seed 44 (about 30 s a clip plus 30 s for the
  series, grain and crops): it gave S -5.9 %, F -20.8 % on the eye dip and F's flicker 1.17/0.46/0.39, as on
  record. The test folder is removed.

## Next steps, in order

1. Step 2, the face scene (prepare while job 634 runs; nothing here needs the device):
   - Start + last picture from a FastH3 render of our own: a close-up face, visible skin texture, lines around the
     mouth, talking to the camera. Either two frames of a clip on disk (ffmpeg, CPU) or one text clip in the job.
     Never a user's or a stranger's picture (so nothing from /home/smarton/chat-run/chili or sharp-chili).
   - Driver: `clip_of` in drive_t1448.py takes cases `ex4|ex1|ex6|mo`, shapes `s|fl|t`; pictures are
     `$T1448_FRAMES/<case>-first.png` and `-last.png`, the prompt is `cases.json[<case>]["video_prompt"]`
     (run1448.sh line 78 sets both, line 84 checks the files). A face case needs: a case name in the regex, an
     entry in a cases file of our own, the two pictures in a frames folder of our own (copy ex4's beside them).
   - Append 'FACE WINDOWS' (cheek, mouth, eyes; x,y,w,h on 1344x768) to the rule file before a face clip is opened.
2. Step 3, the face job (submit as soon as job 634 has ended: one job of ours in line at a time; 600 s, one load,
   about 420 s of device work): plan in arm blocks, seeds 44 then 42: S `f4-eu`, F `f3r1-2e`, 2+2 `f2r2-2e`,
   3+2 `f3r2-2e`, 4+1 `f4r1-2e`, F at denoise 0.2 `f3r1-al` = 12 clips (about 95 s of renders + 84 s load +
   60 s cold + 4 s a clip). Launch: `tt-project/harness/bin/ttp detach face1448 --idle-ok "waits on the blx04
   broker" -- bash tt-project/t1448/seq1448.sh face srv <plan file> -` after putting the face settings of
   post1448.sh in the environment (see its header: PAT, R, FIRST, PIC, WINS, EYES, HEDGE=0, FLABEL=F, GB, REF=-,
   EZOOM=3). chain1448.sh caps this task at 3 jobs over all `*.ran`.
   grain1448.py has the hedgehog's windows fixed (FUR, SIGN, LEAVES, EYES): give it the cheek window for the face.
3. Hedgehog rows of job 634: look at crops/eyes-s44.jpg (at most 1600 px wide; downscale) before a number, then
   `head -c 1500` of headturn/j1/ROWS.txt. table1448.py takes an arm's first clip as its cold one (dropped from
   the warm seconds): check against `renders.jsonl` order. Then delete the measured lossless frames
   (`rm /home/smarton/fasth3/data/t1448/out/srv/srv-ex4fl-10-<...>.yuv`, each path literal).
4. Step 4: note `ROWS fast-stream face` (at most 3 parts under 1,100 characters; table path in the note; `du -sh
   /home/smarton/fasth3/data/t1448`; the gap, reconcile and model-card lines; saturation rows for task 1449).
5. Step 5: an arm that holds on both scenes gets the chained test (driver tokens `...-c1` to `-c4`, each made from
   the previous clip's last frame) beside F and S, then its keys to sulphur (`ttp note --to sulphur`, ends with
   [Authored by AI]). None holds: rows only, the coordinator decides.

## Facts worth keeping

- Tree ltx-rt 74d30a3909cd (copy /home/smarton/fasth3/data/t1422/tree-74d30a3909cd), build e73131f2687c, label
  `srv`, weights v1t; same as 1422's, so its S and F hedgehog clips stand.
- Reference rows (1422, hedgehog): S dip -11.4 % at 10.2 s; F -21.0 % at 6.7 s, flicker fur/sign/leaves
  1.170/0.453/0.387, kept background 0.757, grain 1.083 of S, saturation 3-5 % over S.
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
