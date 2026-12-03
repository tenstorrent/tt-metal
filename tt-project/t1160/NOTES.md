# Task #1160 notes (LightX2V against HyperFlow at frame 120, 1344x768, base H3: clip length or picture size)

Times are PST (host clock is UTC, PST = UTC-8). Updated 18:20 PST 2026-12-02, run 4331: THE TASK IS FINISHED (see the
last section). Earlier sections are the notes of runs 4290 and 4320.

## Done
- Step 0: the notes fix in `/home/smarton/fasth3/private/hyperflow-8fwd/DIFF.txt` (dated correction, lines 228-234).
- Step 1: the rule, written 11:47 PST before any clip existed and not to be rewritten:
  `/home/smarton/fasth3/private/hyperflow-8fwd/RULE-SIZE-LENGTH.txt`
  (sha256 3782fab73cdebb4e5fb6ca26b81beb36dbe43de7d501d7725c9a47c525d9535d). Later changes only as dated lines at its end.
- Step 2: four clips on blx04, ltx-rt head 4e1ea29b1714 (build in worktrees/t1140-land), tree defaults, case ex4 start
  frame, seed 44, one job a clip, all four kept:
  - hf124 (HyperFlow 8 forwards, 124 frames): blx04 job 253, rendered 13:16 PST, device 103.863 s
  - lx124 (LightX2V 4 forwards, 124 frames): blx04 job 254, 13:18 PST, 24.281 s
  - hf243 (HyperFlow 8 forwards, 10 s): blx04 job 256, 13:22 PST, 39.694 s
  - lx243 (LightX2V 4 forwards, 10 s): blx04 job 271, 15:32 PST, 36.34 s
  Records and frames: `/home/smarton/fasth3/data/t1160/out/<label>/<label>-ex4s-n<frames>-f<8|4>-a-s44.{json,yuv}`.
- Step 3: post1160.py read both pairs (log `after1160.post.log`) into
  `/home/smarton/fasth3/private/hyperflow-8fwd/size-length/` (clips, look, diff, stills, crops, diffstills, sheets, pairs,
  numbers.json, rows.txt, index.html). Both pairs are like for like (commit, start noise, seed, frames, start picture).
  LightX2V / HyperFlow whole-frame sharpness, lossless row:
  - pair-124: frame 0 1.120, frame 24 1.364, R120 1.441, mean of frames 100-123 1.449; windows at frame 120: sign text
    1.274, leaves 1.113, centre 1.236. Sharpness at frame 120: HyperFlow 93, LightX2V 134 (start picture's own 75).
  - pair-10s: frame 0 1.064, frame 24 1.441, R120 1.578, mean of frames 100-123 1.549; windows: sign text 1.465, leaves
    1.188, centre 1.363. Sharpness at frame 120: HyperFlow 91, LightX2V 143.
  Served row beside it (decides nothing): R120 1.450 and 1.633.
- My own read (an AI read stills, 4x crops, 8x zooms, Laplacian maps and difference stills at frames 24 and 120 of both
  pairs; nobody watched motion):
  - sign text: LightX2V's letter edges a little crisper and the letters a little brighter; HyperFlow a touch softer, every
    letter held, nothing smeared away or missing.
  - leaves: LightX2V's leaf edges and veins a little crisper (line structure in the Laplacian map where HyperFlow's is
    more diffuse); marginal at 124 frames, clearer at 10 s.
  - centre (flat wall, hose-reel top): no difference I can see.
  - difference stills at frames 24 and 120: static background in both clips, only the animals move, no grain or flicker
    signature. Nothing takes the verdict away. The two clips move differently at frame 120.
  - the start picture's crop sits about 8 px off the clip frames' crop and looks softer than both clips in the crop
    sheet, so "share of the start picture's own" inside a window compares slightly different content.
- Verdict by the rule: the gap shows in pair-124 and in pair-10s (number 1.25 or over, two of three crops) =>
  "the gap comes with picture size (it is there at 124 frames already)". It is small to the eye. (R124 - 1) / (R10s - 1)
  = 0.76 as a reading only: LightX2V sharpens a little further at 10 s (134 -> 143), HyperFlow does not move (93, 91).
  Why, as far as the readings carry: on the static sign text HyperFlow holds the start picture (0.98, 1.00) and LightX2V
  is sharpened beyond it (1.25, 1.46); leaves: HyperFlow 1.24, 1.23, LightX2V 1.38, 1.46.
- Added after the rule, deciding nothing (zoom1160.py -> `zoom-124.log`, `zoom-10s.log`, pictures in `size-length/zoom/`;
  edge1160.py -> `edge.log`): the extra Laplacian energy sits on the edges both clips share (LightX2V / HyperFlow 1.49 at
  124 frames, 1.67 at 10 s, served export, frame 120) far more than on the flat half (1.11, 1.29, and tiny in absolute
  terms: 3.7 against 4.1-4.7); overshoot at the sign's letter edges is the same in both clips (10.4 against 10.6 luma
  levels at 124 frames, 10.3 against 11.1 at 10 s: no halo of LightX2V's own); power by spatial frequency rises with
  frequency in the sign text (1.09 -> 1.47 at 124 frames, 1.13 -> 1.80 at 10 s) and is level or lower in the top band on
  the leaves (0.86, 0.97: not grain). LightX2V's letter edges are about 13 % steeper and its bright strokes 4-6 luma
  levels brighter. The variance of the Laplacian squares such differences, so 1.44-1.58 reads bigger than the crops look.
  Part is plain contrast: luma gain 0.878-0.884 (LightX2V) against 0.859 (HyperFlow).
- First frames (lossless, share of the start picture's own): LightX2V 1.23 (frame 0) -> 1.43 (frame 4) -> 1.61 (frame 24)
  at 124 frames, 1.19 -> 1.40 -> 1.69 at 10 s. HyperFlow 1.10 -> 1.08 (frames 2-3) -> 1.13-1.15 from frame 4 at 124
  frames; 1.12 -> 1.05 (frame 3) -> 1.15 (frame 6) at 10 s.
- Darkening on ltx-rt, still pixels against the start picture (faithful 0.859 x + 16): HyperFlow 0.859 x + 13.8 at frame
  120 (about 2 levels darker from frame 0 on); LightX2V 0.878-0.884 x + 12.0-12.7.

- The ltx-rt part of the answer is already in `/home/smarton/fasth3/private/hyperflow-8fwd/TABLE.txt`: section
  "== size-length-1344x768" from line 139 (appended 17:35 PST 12-02 by run 4320; its text is
  `table-section-ltxrt.txt` here; the file before the append: `/home/smarton/fasth3/data/t1160/TABLE.before-1160-section.txt`).
  Main's part is appended below that section's rows as a dated addition, never by rewriting the section.

## Jobs so far (blx04, 600 s preemptable; run times from the broker logs)
253 (223.3 s), 254 (129.1 s), 256 (176.3 s), 271 (148.0 s): the four ltx-rt clips. 291 (164.0 s): tt-metal main,
LightX2V, clip kept. 290 (564.7 s): tt-metal main, HyperFlow, no clip. 302: tt-metal main, HyperFlow, second try.
23.4 box-minutes without job 302; at most 33.4 with it (the spec: 6 jobs, about 35 box-minutes).
- Job 290 was a real try, not a dropped job: load 400.7 s (the HyperFlow transformer has no leaf made by main and is
  converted in memory, 350.7 s; LightX2V's is read from task 1060's leaf in 63.6 s), then with cold kernels text encode
  48 s and start-frame encode 62.5 s, 8 forwards 21.7 s, and its own timeout (pytest-timeout 555 s) cut it while the VAE
  decoder's weights loaded. First error line (`/var/log/tt-device-broker/2026-12-02_234957_290.log`, line 1037):
  `E       Failed: Timeout (>555.0s) from pytest-timeout.`; exit 7, device healthy after it (32/32 chips).
- The chain read job 290 as "dropped from the line; no try" and submitted job 302 at 16:43 PST: its check for our
  script's lines did not allow for the broker log's `[HH:MM:SS] [stdout] ` prefix. Job 302 is therefore the task's 7th
  job, one over the spec's 6. Run 4320 fixed the check in chain1160.sh, wrote `290` into `mhf243.ran`, added a
  correction line to `mhf243.results`, and took job 302 up once with `T1160_CAP=7` and 2 jobs at most for the chain:
  whatever job 302 ends with, the chain submits nothing more. Say the 7th job plainly in the hand-off.
- Job 302 has the kernels of jobs 290 and 291 (`/home/smarton/fasth3/data/t1160/jit-main`), so after the load it needs
  about 75-85 s where job 290 needed over 150 s: about 490 s in all against the 555 s cut, if the in-memory conversion
  again takes about 351 s. It is CPU work and the host was loaded (load average 82-88 at 17:28-17:38 PST), so a second
  cut is possible. No main-made HyperFlow leaf exists on the box (the ones under `data/t*/dit_cache/` are ltx-rt's:
  not linked, the pair must be main's own conversion).
- `mlx243.results` says "2 clips kept under mlx": that counts the `*.json` files (the clip's record and `times.json`).
  One clip is kept.

## Finished (run 4331, 18:20 PST 2026-12-02)
- Job 302 (tt-metal main, HyperFlow, second try) completed: exit 0, 453.5 s broker time, device 60.812 s, clip kept,
  rendered 17:55 PST. Log `/var/log/tt-device-broker/2026-12-03_004329_302.log`. The chain submitted nothing more.
  Seven jobs in all (253, 254, 256, 271, 290, 291, 302), one over the spec's 6; 1858.9 s = 31.0 box-minutes.
- `aftermain1160.sh` read the main pair at 17:58 PST (post rc 0, zoom rc 0, edge rc 0). Run 4331 fixed one line of
  post1160.py (a main clip's "rendered" time is its main record's, not the twin record's rewritten at each read) and
  reran it (`aftermain1160.post2.log`): only rows.txt's line 76 changed (job 291: 16:43 PST, was 17:55 PST).
- pair-main-10s (tt-metal main ef845e9eb28a, same start frame, seed, start noise 3cf73970d8b8d41b as ltx-rt's pair-10s):
  sharpness at frame 120 HyperFlow 91, LightX2V 146; LightX2V / HyperFlow frame 0 1.039, frame 24 1.553, R120 1.597, mean
  of frames 100-123 1.664; windows sign text 1.549, leaves 1.200, centre 1.491; served row R120 1.552.
- My own read of main's sheet, 4x crops, 8x zooms, Laplacian maps and difference stills at frames 24 and 120 (an AI;
  nobody watched motion): sign text and leaves a little crisper in LightX2V (two of three crops), centre level => the gap
  shows on main. Main beside ltx-rt at 10 s: 1.597 beside 1.578, the same verdict by the rule => main shows the same gap.
- Verdict of the task: the gap is there at 124 frames (1.441) and at 10 s (1.578) => by the rule it comes with picture
  size, not clip length (at 448x256 task #1124 read the pair level: 1.01-1.07). LightX2V is sharpened beyond the start
  picture (sign text 1.25-1.49 of it), HyperFlow holds it (0.96-1.00). Main shows the same, so ltx-rt did not add it.
  Darkening is in both adapters and on main too.
- TABLE.txt: main's part appended 18:02 PST as a dated addition from line 224 by `tablemain1160.py` (text copy
  `table-section-main.txt`); before sha256 395c76b62bc4... (copy `/home/smarton/fasth3/data/t1160/TABLE.before-1160-main.txt`),
  after sha256 b0c9eb4a0eba9d58fad27fc4298ca7a6e33a5d1f45d747f21119bc867da4d865. It also carries the correction that
  job 290 was cut by its own 555 s test timeout (the section above it says "600 s limit").
- Receipts on o413 and o440 filed 18:15 PST.
- Clean-up done: the six `.yuv` raw frame files (the lossless `.mkv` copies in `size-length/clips/` stay), the two
  dangling `.yuv` links in `size-length/main-records/`, and `jit`, `jit-main`, `dit_cache`, `dit_cache-main`, `tmp` under
  `/home/smarton/fasth3/data/t1160/` (link targets under t1060, t772 and /home/sulphur/tt_dit_cache checked: still
  there). The data folder is 505M (job records, logs, the tree copy, the TABLE copies).
- Still open on purpose: ledger entries 6978 (the data folder, undo `rm -rf /home/smarton/fasth3/data/t1160`, ends
  2026-12-09 11:47 PST) and 6979 (the result files the user reads, ends 2026-12-31).
- Not checked: motion (nobody watched the clips play), audio, VBench, other seeds and scenes, the authors' code on CPU
  at 1344x768.

## Next step
None. No further device job for this task.
