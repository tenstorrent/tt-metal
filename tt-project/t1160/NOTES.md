# Task #1160 notes (LightX2V against HyperFlow at frame 120, 1344x768, base H3: clip length or picture size)

Times are PST (host clock is UTC, PST = UTC-8). Written 15:58 PST 2026-12-02, run 4290 (replaces the notes of run 4241).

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

## Running while no worker is here (detached from run 4320)
- Step 4, the tt-metal main pair at 10 s (the rule: "10 s if both do"), tt-metal main ef845e9eb28a (build in
  worktrees/t1108-main), same start frame, seed and start noise (3cf73970d8b8d41b).
- chain `mhf243` (rc `tt-project/state/runs/4320/mhf243.rc`): watches job 302; started as
  `env T1160_RUN=runm1160.sh T1160_SHA=ef845e9eb28a370e7f7c19f3cba6dd46803dddc5 T1160_TREE="tt-metal main" T1160_CAP=7
  bash tt-project/t1160/chain1160.sh mhf243 mhf n243 - 2`. Never relaunch it with a higher cap.
- `aftermain1160.sh`, detached as `t1160-aftermain3` (rc `tt-project/state/runs/4320/t1160-aftermain3.rc`, started
  17:33 PST, 8 h limit): waits for `mhf243.done` (`mlx243.done` is there), writes a progress line about every 90 min,
  then, if both main clips are kept, runs post1160.py for `pair-main-10s`, zoom1160.py (`zoom-main.log`) and
  edge1160.py (`edge-main.log`), and writes `aftermain1160.done`. Its log: `aftermain1160.log`; the read's log:
  `aftermain1160.post.log`. It judges nothing. post1160.py rewrites `size-length/rows.txt`, `numbers.json` and
  `index.html` with the main pair added.

## Next step at the wake
1. `cat aftermain1160.done aftermain1160.log mhf243.results`. If job 302 failed: quote the last 20 lines of its broker
   log (`/var/log/tt-device-broker/*_302.log`) and its first error line. No further job: the answer then carries the
   ltx-rt verdict, main's LightX2V clip kept and main's HyperFlow "not rendered", with a follow-up for a job built
   differently (a first job that only converts and writes main's HyperFlow leaf, as drive_main1177 does, then a job that
   renders from it: the in-memory conversion leaves too little of 600 s).
2. `numbers.json`: `pair-main-10s` like for like (same commit, seed, start picture; start noise equal to ltx-rt's
   3cf73970d8b8d41b: `noise_same_as_ltx_rt` in `main-records/`).
3. Open main's sheet, crops, zooms and difference stills at frames 24 and 120 myself; apply the rule to main's pair.
   Print R120 of main beside ltx-rt's 1.578 (the chat agent's main reading at 10 s was 158 / 97 = 1.63).
4. Append main's part to the TABLE.txt section as a dated addition at the end of the file: the `-- pair-main-10s` rows
   from the new `rows.txt`, main's verdict line by the rule with both R120 side by side, the zoom-main and edge-main
   readings marked "added after the rule; decides nothing by itself", one line on what I saw in main's crops, that an
   AI read stills and crops and nobody watched motion.
5. Receipts: `ttp obligation receipt o413 "<evidence>"`, `ttp obligation receipt o440 "<evidence>"`.
6. Clean up: the `.yuv` frames, `/home/smarton/fasth3/data/t1160/jit`, `jit-main`, `dit_cache*`, `tmp` (`dit_cache-main`
   holds links to t1060's leaves: remove the links, not the targets); ledger entries 6978 (data folder) and 6979 (result
   files); commit `zoom-main.log`, `edge-main.log` and the notes with tp-commit; `tp-commit --check`.
7. result.json: status done, `message` = the full answer for the chat (no AI tag), `no_push`, `cells`, the 7th job said
   plainly, what is not checked (motion, audio, VBench, other seeds and scenes, the authors' code on CPU at 1344x768).
