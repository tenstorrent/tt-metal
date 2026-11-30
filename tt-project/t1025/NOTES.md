# t1025: Mystic Turbo 0.25 on a t2va pipeline, the blind drink-can look (dense against Sol, 8 and 4 steps)

Orders o225 (msg 1613) and o93. Push branch ltx-rt. Times PST. Run 3715 from 18:59 PST 11-29.

## The rule and the procedure, written before any clip of this task exists (run 3715, 19:10 PST 11-29)

Nothing below is rewritten after a result. A later correction may only be stricter and is added as its own dated line.

Cells (5), each 4 pairs = the drink-can request (sulphur bench case ex2) at seeds 4243, 4249, 4255, 4261, 1344x768,
file v1tm025 (0.25 fuse), a t2va pipeline, arm `dense` (H3_SOL_ATTN=0) against arm `default` (no Sol switch set):
t2va-mystic-i2v-10s-8, t2va-mystic-t2v-10s-8, t2va-mystic-i2v-6s-8, t2va-mystic-i2v-10s-4, t2va-mystic-t2v-10s-4
(the spec's t2va-i2v-10s-8, t2va-t2v-10s-8, t2va-i2v-6s-8, t2va-i2v-10s-4, t2va-t2v-10s-4).

Pass or miss per cell: task 997's rule of 'Run 3659' (tt-project/t997/NOTES.md), unchanged:
- The look is blind: a reader who has not seen the key marks, per pair, which of A and B is visibly worse at viewing
  size (soft texture or print, a doubled, missing or smeared object, artifacts), or neither. Then the key is applied:
  d = pairs where the default is worse, e = pairs where dense is worse.
- A cell fails if d - e >= 4, or any pair shows tile seams or grid artifacts in the default, or imaging quality
  (VBench) is lower than dense beyond its spread, or the background rule fails (mean ratio over the line on 5 or more
  counted pairs with a mean difference over 0.1 px a frame).
- A cell passes if d - e <= 1 and none of the above.
- d - e of 2 or 3: by kind, as #997 fixed it (root commit 042afa0f434): the cell fails if any counted default-worse
  pair is a smeared or blurred label or print, a doubled, missing or extra object, or a deformed face or hand,
  whatever the reader's `plain` field says; it passes with the note only if every such pair is texture (fur, spines,
  fabric) that only differs.
- The fine-detail ratio, PSNR, PCC and the audio cosine are a first pass beside it, never a verdict; a first-pass miss
  is reported, never dropped.
- Here a cell has 4 pairs, all of them can pairs, and this look is the only look (in #997 the can marks were counted
  with a 20-pair first look). The thresholds are not scaled: d - e <= 1 passes and the default-worse pair is named.
- Background with 4 pairs a cell (stricter than #997, never looser): the 5-pair minimum cannot be met in one cell,
  so a cell also fails if its own counted pairs (2 or more) have a mean ratio_own over the tool's line with a mean
  difference over 0.1 px a frame. Reported per cell and pooled per job kind (image, text). Tool:
  /home/smarton/fasth3/private/background-stability/TOOL (t990/bgstab.py), its own counting.
- A cell that misses comes out of the t2va default (`SOL_DEFAULT_ON_T2VA`, policy.py), one cell a commit; a passing
  cell gets no code change.

The blind procedure, as #997 committed it (root commits 042afa0f434, 4fa597e2533; tools can20.py, tally20.py, copied
here as can1025.py and tally1025.py with only the cells and folders changed):
- Pictures: one full-size window of 672x576 px, the same for both arms of a pair, at 62%, 75%, 87% and 97% of the
  clip, A beside B in an order drawn per pair by a seeded draw (seed string "t1025 can <pair>"), 2 pictures a pair,
  nothing scaled. The key (which side is which arm) goes to `can-key.json` in the post folder, apart from the
  pictures; the readers never get it.
- Window: start-frame cells x 672-1344, y 192-768. An overview at quarter size with the window drawn checks the can is
  inside; a pair's window may move, the same for both arms. Text cells have no shared first image: the window is placed
  per pair by this run on an overview of both arms so that it holds the can in both arms at the four frames; a pair
  with no can, or whose can does not fit one window in both arms, is left out and named. Placing a window uses the
  quarter-size overview only; this run does not compare the arms on it.
- Readers: two per pair, new subagents given only the pictures' folder and the pair names: reader 1 on the run's
  model, reader 2 on opus. #997's prompt. Marks per pair: worse A, B or neither, kind, plain (seen without a
  side-by-side or not), note, seams.
- Counting, per reader: a pair is default-worse (d) if that reader's mark says so; dense-worse (e) if it says dense is
  worse. Then the rule above per reader. The stricter of the two readers' verdicts stands, never the looser.
- Seams or grid artifacts marked in the default by either reader: this run opens that pair's pictures itself before
  the verdict; confirmed = the cell fails.
- Every look here is by AI readers on stills and full-size crops. No person has played the clips; the playable
  side-by-side pairs go to the sheet folder for the user.

Also reported per cell, not part of the look: VBench (fasth3-score only), background ratio, the audio's own quality,
clip times dense and default, PSNR/PCC/audio cosine against dense.

## Run 3715 state (written 19:52 PST 11-29, after the look; nothing above this line was changed)

Renders (blx04 broker only, each job under 600 s): jobs 498 (start frame 10 s and text 10 s at 8 steps, part), 502 (the
rest of the 8-step cells, start frame 6 s) and 505 (the 4-step cells); chain `chain1025r` ended 19:29 PST rc 0; 40
clips, 4 can seeds (4243, 4249, 4255, 4261) x dense and default x 5 cells, 1344x768, at ltx-rt 9cf21b09f31b, schedule
as sulphur serves it (tau 1.13, 3 dense steps, pooled; `dddsssss` at 8 steps, `ddds` at 4). No further device job.
- clips: /home/smarton/fasth3/data/t1025/out-land-9cf21b09f31b/<cell>/{dense,default}_s<seed>.mp4 (+ results.jsonl)
- numbers: /home/smarton/fasth3/data/t1025/post/ (cells.txt, cells.json, can-tally.txt, can-marks-*-r{1,2}.json,
  can-key.json, vb/, bg/); audio: /home/smarton/fasth3/data/t1007/post/audio/t1025-<cell>/audio.txt
- sheet: /home/smarton/fasth3/private/sol-mystic-ref-sheet/m025/t2va-can/ (can/ the 40 blind pictures, crops/ the same
  windows named, dense left, play/ 20 side-by-side clips 1288 px wide, bg/ the background pictures, old/ step 6)

The look by the rule above (two AI readers on stills, 4 can pairs a cell; d = default worse, e = dense worse):
- t2va-mystic-i2v-10s-8: reader 1 d=4 e=0, reader 2 d=4 e=0: FAIL
- t2va-mystic-i2v-6s-8: reader 1 d=3 e=0, reader 2 d=3 e=1 (label): FAIL
- t2va-mystic-t2v-10s-8: reader 1 d=1 e=0, reader 2 d=1 e=1: pass; VBench imaging within spread (+0.0002), background
  rule cannot fail (0 of 4 pairs count): PASS, no code change
- t2va-mystic-i2v-10s-4: both readers d=2 e=1: passes the look; background holds (ratio 1.05); VBench was still being
  scored at this line
- t2va-mystic-t2v-10s-4: reader 1 d=2 e=0, reader 2 d=3 e=0 (label): FAIL
No seams or grid artifacts marked in any pair.

Code (task branch ttp/t1025-..., base 9cf21b09f31b, 37 added lines, one cell a commit):
- 84177bc268e start-frame 8 steps: Sol up to 6 s only (cell i2v-10s-8)
- e228d1598d4 start-frame 8 steps: dense at every length, entry 0 (cell i2v-6s-8)
- 983cab267a1 text 4 steps: Sol up to 6 s only, was 15 s (cell t2v-10s-4; 6 s itself was not looked at)
Checks on 983cab267a1: six-file host suite 261 passed 1 skipped; Sol schedule file 222 passed; `ttp checks --target
origin/ltx-rt` 4 of 4; each changed test row fails on its parent commit (run folder base-check-{1,2,3}.txt); opus
review lane pass (ponytail.json). `ttp push --detach` started 19:46 PST (marker
tt-project/state/pushes/t1025-20261130-034645-2886857.json).

Clip times, timed clips (dense / default): i2v-10s-8 16.39 / 13.80 s; t2v-10s-8 16.05 / 13.37 s; i2v-6s-8 9.83 /
8.74 s; i2v-10s-4 9.15 / 8.70 s; t2v-10s-4 8.93 / 8.34 s. The per-step reconcile is in cells.txt.

Step 6 (one can pair a cell, seed 4243, clips already on disk, same two readers; post-old/can-tally.txt): the 0.75
fuse's mystic-i2v-10s-8 is the one cell both readers mark against the default (d=1 e=0 each): it needs the 20-seed
extension first. One reader against the default: 0.25 r2v-10s-8, 0.25 t2v-6s-8, 0.75 r2v-6s-8. The four t2va keyframe
cells (last frame, first and last, 6 s and 10 s) have no can clip on disk. Nothing changed on one pair.

Sent: sulphur note f9157c63cbe81fe6 (8-step result, 19:47 PST). Scoring streams vb1025-1..4 (detached, rc files in
state/runs/3715/) fill post/vb/; `python_env/bin/python -I tt-project/t1025/first1025.py table` rewrites cells.txt.
Next: landed note once the push ends; the 4-step note to sulphur once i2v-10s-4's VBench is in (imaging "lower" =
the cell fails: one more commit lowering `("image", 4)`); result.json.

## Run 3715, later (appended 20:03 PST 11-29; the rule section, lines 5-60, is unchanged)

Correction to the heading above: that section was written at 19:48 PST, not 19:52 PST.
- Landed: ltx-rt 983cab267a14 at 19:49 PST 11-29 (push 19:46:45-19:49:04 PST, marker
  tt-project/state/pushes/t1025-20261130-034645-2886857.json; landed note posted). No device job is left.
- t2va-mystic-i2v-10s-4, VBench on 8 of 8 clips (20:03 PST), dense / default: subject 0.8542 / 0.8535, background
  0.9142 / 0.9138, imaging 0.7351 / 0.7346 (gap -0.0005, dense's seed sd 0.0195): all within spread. PASS; the
  `("image", 4)` entry stays at 15 s (only 10 s was looked at).
- t2va-mystic-t2v-10s-4, VBench on 8 of 8 clips: subject 0.9674 / 0.9674, background 0.9572 / 0.9531, imaging
  0.7087 / 0.7085: all within spread. VBench does not see the softer print the readers marked; the cell fails by the look.
- Sulphur: notes f9157c63cbe81fe6 (8-step cells, 19:47 PST), e9262322369d2c5d (4-step cells and the landing) and
  88e25600e6b9b711 (start frame 4 steps passes, 20:04 PST), all replies to its note 96220e56716d9f7b.
- For user message 1731 (orders o271 and o272, coordinator update 19:51 PST: "each individual video to be playable on
  its own"): the sheet has clips/ (the 40 single clips with sound, hard links to the data folder, named
  <cell>_<dense|sol>_s<seed>.mp4) and index.html (`done1025.py page`). The rank-1 render of the old test cases is
  another task's: nothing was started for it here.
- Hand-off: `python_env/bin/python -I tt-project/t1025/done1025.py result <run dir>` (from the project root, after
  `first1025.py table`) builds result.json from post/cells.json, handoff1025.md (the texts) and handoff1025.json.
- Left at this line: VBench of t2va-mystic-i2v-10s-8 and t2va-mystic-i2v-6s-8 (both fail by the look; streams
  vb1025-1..4 are scoring them, expected about 20:20 PST); then the obligation receipts (o225, o93) and result.json.

## Run 3723 (appended 20:25 PST 11-29): after the host reboot, the task is finished

- The host rebooted at about 20:08 PST 11-29 and cut run 3715 while the last 10 clips were being scored. Nothing of the
  deliverable was lost: ltx-rt is still at 983cab267a14 (`git ls-remote`, 20:18 PST), the landing's evidence is in
  tt-project/state/runs/3715/ (hostsuite.log, checks.out, base-check-1..3.txt, ponytail.json), no device job was open.
- Scoring streams vb1025-1..4 restarted 20:14 PST in run 3723; all four ended rc 0 by 20:23 PST; all 40 clips have a
  `^VB ` line.
- t2va-mystic-i2v-10s-8, VBench on 8 of 8 clips: subject 0.8504 / 0.8516, background 0.9096 / 0.9123, imaging
  0.7325 / 0.7341: all within spread. The cell fails by the look (4/0, 4/0).
- t2va-mystic-i2v-6s-8, VBench on 8 of 8 clips: subject 0.8775 / 0.8777 and background 0.9238 / 0.9218 within spread;
  imaging 0.7277 / 0.7345, gap +0.0067 against dense's seed sd 0.0066 (gap se 0.0024): HIGHER for Sol. The cell still
  fails by the rule written first (label pairs, 3/0 and 3/1): the rule has no clause by which a higher VBench score
  lifts a look failure, and it was not rewritten. The hand-off says so, and the 20-seed follow-up names this cell first.
- So VBench is lower in no cell and sees none of the three look failures.
- done1025.py words that line from the data (a higher score in a failing cell gets its own sentence); handoff1025.md
  names tt-project/state/runs/3715/ for the base-check files and the third sulphur note; `done1025.py result
  tt-project/state/runs/3723` wrote the hand-off (status done). No further sulphur note: the two cells were reported
  as failing and are dense already.
- Nothing is left open in this task. Follow-ups are in the hand-off (three can looks).
