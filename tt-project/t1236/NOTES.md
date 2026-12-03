# Task #1236 notes (ErosMax one pass against the card's two-pass recipe; user's order, message id 2802)

## State at 07:45 PST 12-03 (run 4517)
- Rule file written before any clip: /home/smarton/fasth3/private/two-pass-erosmax/RULE-2P.txt
  (sha256 d12f3fecf9f070348f156c77947fbf36724b313a4df80be2d562c4cfcf18f2f2). Never rewrite it; additions only as a
  dated paragraph at the end.
- Data folder /home/smarton/fasth3/data/t1236 (prep1236.sh ran: tree of ltx-rt 51a4e808fa4c, cache links, kernel
  cache copy of task 1230's, frames, cases). No leaf is built. blx04 change ledger: #7189 (data folder, undo
  `rm -rf /home/smarton/fasth3/data/t1236`), #7190 (result files in /home/smarton/fasth3/private/two-pass-erosmax/).
- Chains launched 07:22 PST with `ttp detach` (run 4517):
  - chain1236e: label v1t (ErosMax), blx04 job 444. Plan ex4s-10-f8-eu-s44-w, ex4s-10-f8-eu-s44, ex4s-10-f8-2p-s44-w,
    ex4s-10-f8-2p-s44; optional ex4s-10-f6-eu-s44(-w), ex4s-10-f4-eu-s44(-w).
  - chain1236m: label v1tm025 (Mystic 0.25), blx04 job 445. The same four plan clips, no optional.
  - `-w` clips are the warm-up renders (not timed, not measured unless the spread is needed: rule (i)).
  - Chain files: tt-project/t1236/chain1236{e,m}.{log,state,results,ran,done}; job output in
    /home/smarton/fasth3/data/t1236/out/{v1t,v1tm025}/ (<name>.yuv, .json, .aud.npy, run.log; `done` or `stopped`).
  - At 07:44 PST both were queued behind jobs 439 (another project's, running), 440, 441, 442, 443.
- After-drivers launched 07:40 PST with `ttp detach --idle-ok` (run 4517), no model run:
  - after1236e = `after1236.sh v1t chain1236e ms`; after1236m = `after1236.sh v1tm025 chain1236m`.
  - Each waits for its chain's .done, runs `fasth3-cpu bash post1236.sh <label>` (export with sound, method.py, dark.py,
    first.py, pair1236.py, table1236.py; log tt-project/t1236/post-<label>.log), appends one line to
    tt-project/t1236/rows-<label>.txt, then scores the timed pair with VBench through `fasth3-score --list`
    (v1t: three fast dimensions, then motion_smoothness; v1tm025: fast only) and appends a second line.
  - rc files: tt-project/state/runs/4517/after1236{e,m}.rc. Output: /home/smarton/fasth3/private/two-pass-erosmax/
    {clips,rows,pairs,crops,sheets}; VBench logs rows/vbench/<label>-<eu|2p>-<fast|ms>.log (a `VB {json}` line each).
- Arms: eu = one pass, 8 Euler forwards, serving's load switches (H3_SOL_ATTN=0, QKV hifi2, AGMM balanced, FF_UP lofi,
  SDPA lofi), no per-request switch for ErosMax (Mystic: H3_SOL_DENSE_JOB=1 as serving sets for its 8-forward
  start-picture job), no sharpen. 2p = one request: MINIMAX_H3_SAMPLER=lcm, LOWRES_STEPS=8, LOWRES_SCALE=2/3
  (896x512 first pass), REFINE_STEPS=3 (denoise 0.3), LOWRES_UPSCALE=learned; the upscaler
  /home/smarton/fasth3/data/t1106/ref/upscaler.safetensors (sha256 e45171c8...e4e9, 364,309,088 bytes) is read at load,
  so the one-pass clips run in a process that also holds it.
- Checked 07:43 PST: the one-pass arm runs what serving runs. Serving (ltx-server 53b0d6c93, ltx_server/h3.py lines
  150-151) sets only H3_SOL_ATTN=0 for ErosMax modes and leaves MINIMAX_H3_LOWRES_STEPS unset (it sets 0 only for the
  text 10 s 4-forward cell, lines 178-179). In the tree (pipeline_minimax_h3.py lines 2746-2751) a start-picture job
  runs a low-res first stage only when the request names it, and LOWRES_DEFAULTS (line 740) has no 8-forward cell.
  The driver removes MINIMAX_H3_LOWRES_STEPS for the eu arm: all 8 forwards at full size. The records' `lowres_forwards`
  must show none for eu.
- Serving's source lines for the table: h3.py 135 (SOL_ENV), 150-151 (OFF_ENV), 161-162 (BASE_MATMUL_ENV), 178-179
  (LOWRES_OFF_CELLS), 186 (H3_SOL_DENSE_JOB), 209 (EROS_V1_FORWARDS: 6, Mystic 8), 210 (STREAM_FORWARDS 4), 312
  (RES_MULTISTEP off: Euler), 335 (DEFAULT_STEPS 8).
- Risk: `_refine_schedulers()` may refuse v1t (task 1106 ran the one-request two-pass only on v1tm025). The driver
  then writes <name>.error and goes on; say so plainly with the reason and report the Mystic pair.

## Next step (the wake reads and judges; no number before the look)
1. Once tt-project/t1236/rows-v1t.txt has its first line: read tt-project/t1236/chain1236e.results, post-v1t.log,
   /home/smarton/fasth3/private/two-pass-erosmax/rows/{table,pair,first,dark}-v1t.txt and out/v1t/*.json (warnings,
   .error files, lowres_forwards). A failed job: quote its last 20 log lines and first error line. If the post step did
   not run: `tt-project/harness/bin/fasth3-cpu bash tt-project/t1236/post1236.sh v1t`.
2. Look at sheets/v1t-open.png, crops/v1t-text-frames.png, -text-big.png, -text-slices.png, -text-slices-v.png and
   frames of pairs/v1t-pair.mp4; check rule (ii) a, b, c; write TABLE-2P.txt with the spec's lines (verdict, background,
   export, model card, sources, reconcile, conclusion, the gap line against 3.7 s).
3. One `ttp notify --severity normal "Two-pass: ..."` with C and W once the ErosMax row exists; then
   `ttp obligation receipt o475 "<evidence>"`; the Mystic row (rows-v1tm025.txt, table-v1tm025.txt) by the same rule;
   commit the generated files with tp-commit; result.json with the C, W, D, P, M, X lines in `message`.

## State at 08:13 PST 12-03 (run 4517): updates taken, job 444 rendered, follow-up ready
- Coordinator update 07:28 PST: set my rows beside task #1235's records (job 155 arm "k" of task #1125: sign text 0.28
  two-pass against 0.59 one pass 8 forwards and 0.90 as served; leaves 0.24 against 0.42 and 0.60-0.65; luma +0.5 at
  frame 120 against -1.0 to -1.4; first frames 0.81 of later sharpness against 1.03-1.09; cost 14.66 s two passes
  (job 951, Mystic first+last), 12.70 s 6 forwards (job 155), 10.00 s 4 forwards, 16.57 s 8 forwards (job 171)); name a
  gap without a guessed reason. Limit now: at most 6 blx04 jobs and 60 box-minutes in all, each 600 s, never 1200.
  Follow-up 11030 folded in: after the "Two-pass:" notify, cells seed2 (ex4, seed 42), scene2 (ex1, seed 44), first-last
  (ex4 first.jpg + last.jpg, seed 44), each two-pass against its 6-forward one-pass twin; a cell not run = "not run".
- Coordinator update 08:02 PST (order o476, user message id 2825): no MINIMAX_H3_DYNAMIC_LENGTH arms here (a separate
  task has them); TABLE-2P.txt names the switch's value per clip (0 for every clip: run1236.sh line 47; setup.jsonl
  `dynamic_length: false`; run.log "denoise path: bucketed (from MINIMAX_H3_DYNAMIC_LENGTH)") and sets my as-served
  one-pass figure beside 0.90 (task #1235, job 155), 0.42-0.50 (the chat) and 0.37-0.41 (task #1230, 8 forwards) with
  what differs. The hand-off says what changed for the order.
- RULE-2P.txt: paragraph (vi) added 08:01 PST before any follow-up clip (sha256 23b7ef04...dbcfd; the first 4848
  bytes are the original, d12f3fec...f2f2). ex1 windows: sign text 600,60,192; poster 272,380,192.
- Follow-up files (commit 533c26d85884): prep1236f.sh (ran: frames/ex1-first.png, casesf.json), drive_t1236f.py,
  run1236f.sh (label v1tf -> out/v1tf), chain1236f.sh (cap 6 over all chains' .ran files), post1236f.sh (export, per-cell
  measures, rows/table-v1tf.txt), pair1236.py (T1236_PIC, T1236_WIN). CPU check passed 08:10 PST. Launch, only after
  the notify: `ttp detach chain1236f --idle-ok "waits on the blx04 broker" -- bash
  /home/smarton/fasth3/tt-metal/tt-project/t1236/chain1236f.sh chain1236f v1tf
  ex4s-10-f6-eu-s42,ex4s-10-f8-2p-s42,ex1s-10-f6-eu-s44,ex1s-10-f8-2p-s44,ex4fl-10-f6-eu-s44,ex4fl-10-f8-2p-s44 - 2`;
  then `tt-project/harness/bin/fasth3-cpu bash tt-project/t1236/post1236f.sh`.
- blx04 job 444 started about 08:06 PST. ErosMax's two-pass was not refused. Records (out/v1t/*.json), pipeline call:
  one pass 8 Euler 16.88 s (steps 1.91 + 7 x 1.823), one pass 6 Euler 12.93 s, two-pass 14.05 s (pass 1: 0.87 + 7 x
  0.72 at latent 32x56; upscaler 0.297; pass 2: 2.44, 1.96, 1.84; sound 0.39; decode 1.28), two-pass warm-up 57.65 s
  (cold upscaler 35.9 s). No warnings; timed clips have 0 program cache misses; warm-up and timed latents equal.

## State at 08:31 PST 12-03 (run 4517): both ordered pairs measured, table written, notify queued, follow-up launched
- Jobs 444 (ErosMax, 8 clips) and 445 (Mystic, 4 clips) completed exit 0; post steps exit 0 (08:18, 08:20 PST).
- /home/smarton/fasth3/private/two-pass-erosmax/TABLE-2P.txt written 08:25 PST with every required line. Key rows:
  C: two-pass 14.05 s against 12.93 s as served (6 forwards; +1.12 s), 16.88 s (8), 9.27 s (4); Mystic 14.05 against
  16.95 s. W: sign text 0.273 against 0.455 as served, unrounded R 0.5992 (rows/unrounded.txt, unrounded1236.py):
  "removed" by the rule's line by 0.001, R 0.614 against 8 forwards; conditions a, b, c hold on stills, crops and time
  slices; plainly about 40% less, a residue left. D: luma two-pass -3.9/-3.3/-4.7/-4.5 against as served
  -6.1/-5.4/-6.5/-7.4. M: Mystic luma -4.1 against -11.6 at frame 120; its sign-text read is not answered (camera moves
  in both clips).
- VBench at 08:25 PST: only the one-pass rows (v1t eu: subject 0.982, background 0.987, imaging 0.785; v1tm025 eu:
  0.950, 0.950, 0.771). after1236e / after1236m still score the two-pass rows (and motion_smoothness for v1t); their
  second lines land in rows-v1t.txt / rows-v1tm025.txt. TABLE-2P.txt's verdict line says "still being scored".
- `ttp notify --severity normal "Two-pass: ..."` sent 08:27 PST (queued: it goes out when the run ends).
- Follow-up (rule (vi)) launched 08:28 PST (blx04 job 453 submitted 08:28:45): `ttp detach chain1236f` (label v1tf, one blx04 job, 6 clips: seed2, scene2,
  first-last, each 6-forward one pass + two-pass) and `ttp detach after1236f` (post1236f.sh, then one line in
  tt-project/t1236/rows-v1tf.txt). rc files tt-project/state/runs/4517/{chain1236f,after1236f}.rc. Jobs used so far: 2
  of 6 (about 8 box-minutes of 60).

## Next step (a standard wake: it reads and judges)
1. rows-v1tf.txt has a line: read /home/smarton/fasth3/private/two-pass-erosmax/rows/table-v1tf.txt (CELL1236 lines)
   and tt-project/t1236/chain1236f.results. A failed job: quote its last 20 log lines and first error line. A cell with
   no clip = "not run".
2. Look per cell before any word: sheets/v1tf-<cell>-open.png, crops/v1tf-<cell>-text-frames.png, -text-slices.png
   (rule (ii) a, b, c). Add the cells and the VBench two-pass rows (rows/vbench/*.log) to TABLE-2P.txt under FOLLOW-UP.
3. Commit rows-*.txt, post-*.log, vb-*, chain1236f.* with tp-commit once their writers ended; `tp-commit --check`;
   result.json `done` with the C, W, D, P, M, X lines and the cells.

## Correction and state at 08:32 PST
- The section above first carried times 10-15 minutes ahead of the host clock (commit 87483bea683f's message too says
  08:45 PST; it was 08:31 PST). The times above are now the clock's.
- VBench fast rows are in for both arms and in TABLE-2P.txt: ErosMax two-pass 0.981 / 0.987 / 0.788 against one pass
  0.982 / 0.987 / 0.785; Mystic 0.959 / 0.954 / 0.780 against 0.950 / 0.950 / 0.771. motion_smoothness (ErosMax) still runs
  (after1236e); its line lands in rows-v1t.txt.
- Follow-up job 453 was pending in blx04's queue.
- For the final hand-off: the two-pass arm reads "removed" by the rule only by 0.001, so name the default-on change as a
  `followups` entry only if the follow-up cells agree: settings MINIMAX_H3_SAMPLER=lcm, MINIMAX_H3_LOWRES_STEPS=8,
  MINIMAX_H3_LOWRES_SCALE=2/3, MINIMAX_H3_REFINE_STEPS=3, MINIMAX_H3_LOWRES_UPSCALE=learned and the load-time
  MINIMAX_H3_LOWRES_UPSCALER file; cells: ErosMax start-picture jobs; off switch: MINIMAX_H3_LOWRES_STEPS unset; cost
  +1.12 s a clip, soft first 3 frames; nothing lands in serving before the 11:00 PST demo (user msg 2825).
- Obligation o475: receipt recorded 08:34 PST. Run 4517 handed off `waiting` on after1236f (rows-v1tf.txt).

## Run 4549, 09:20 PST 12-03: follow-up cells read, final hand-off
- Job 453 (chain1236f) completed exit 0: submitted 08:28 PST, on the device 08:57-09:01 PST, 6 clips under v1tf,
  MINIMAX_H3_DYNAMIC_LENGTH=0 in all six. Jobs used 3 of 6 (444, 445, 453), about 12 of 60 box-minutes. Nothing of this
  task runs or waits on blx04.
- Verdicts by RULE-2P.txt, on the export (rows in TABLE-2P.txt under FOLLOW-UP ROWS; numbers rows/table-v1tf.txt):
  seed 44 R 0.599 removed by 0.001; seed2 (ex4 seed 42) R 0.41 not answered, the camera moves in both clips, and in
  the two-pass clip the wall sign fades out between frames 96 and 144; scene2 (ex1 seed 44) R 0.376 not answered, the
  one-pass camera moves over frames 25-150 (frames 160..last, both still: 0.72); first-last R 0.702 reduced.
  Count: removed 1, reduced 1, not answered 2. "Removed" is not shown on the second seed or scene; the two-pass
  flicker (0.26-0.31) is above the LightX2V level (0.14-0.17): reduced, not removed.
- Extra reads on the lossless frames (extra1236.py; rows/extra-v1tf.txt and .json in the result folder): a flicker
  step every 17 frames in both arms, on the export and the lossless frames (the video VAE's chunk is 17 pixel frames,
  packing.py line 49; cause not tested); per pixel on the lossless frames the still pairs are nearly level (R 0.93),
  on 8x8 block means R 0.75-0.79, on the export 0.60-0.70.
- motion_smoothness (ErosMax, seed 44): two-pass 0.99607, one pass at 8 Euler forwards 0.99565.
- The 'Two-pass:' notice of run 4517 was not resent (update of 08:41 PST). tt-project/t1123/page1123.py is not this
  task's file and is no longer modified in the root.
- Default-on: not proposed. The follow-up cells do not agree on "removed"; the change is named in result.json's
  followups as held for the user's word, with its settings, off switch, cost and caveats.
- Nothing is left to do for this task.
