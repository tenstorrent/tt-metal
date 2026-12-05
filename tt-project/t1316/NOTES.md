# Task 1316: per-clip cuts of the 10 s first+last-frame ErosMax stream clip (order o497, message ids 3131 and 3155)

Result folder: /home/smarton/fasth3/private/stream-cuts (LIST.txt = the ranked list from records, RULE-CUTS.txt = the
rule, written before any clip was opened and never rewritten; TABLE-CUTS.txt and the page come after the jobs).
Data folder: /home/smarton/fasth3/data/t1316 (ledger #7345): tree-1f60777b73a1, dit_cache, jit, frames, out/<label>.

## What runs
- Every arm runs ltx-rt's head 1f60777b73a1 on task 1140's build (worktrees/t1140-land, build e73131f2687c). Serving's
  tree is f08d45a1ebf1 (blx04 serves d38be857ad21 since 12-04 23:15 PST); 1f60777b73a1 adds the chunk-join fix of task
  1299 to it. The stream clip's switches are serving's (h3.py at aca13af82): H3_SOL_ATTN=0, qkv hifi2, agmm balanced,
  ff-up lofi, sdpa lofi, MINIMAX_H3_DYNAMIC_LENGTH=0; no per-request switch. Every clip is rendered with
  MINIMAX_H3_PROMPT_REUSE=0 (a stream sends a new prompt each clip: the text encode is paid every clip).
- Two jobs, because the Sol and decode-overlap switches are read at load and two loads do not fit one 600 s job:
  - job 1, label srv (plans/srv.plan, optional plans/srv.opt): as served 4 forwards (f4-eu), two passes 4 small + 1
    full (f4r1-2p), 3 small + 1 full (f3r1-2p), one pass at 3 forwards (f3-eu), the served arm again (-b, with its own
    warm-up -wb because the AdaLN tables hold 128 rows); optional 4 small + 2 full (f4r2-2p, the blur task's arm).
  - job 2, label sol (plans/sol.plan, optional plans/sol.opt): load with H3_SOL_ATTN=1 H3_SOL_TAU=1.13
    H3_SOL_DENSE_STEPS=3 H3_VAE_TILE_OVERLAP=32. Arms: d (all 4 forwards dense = the overlap-32 cut alone), s2 (ddss),
    s3 (ddds), f4r1-2p (the stack: two passes + overlap 32; its forwards are all dense), optional s1 (dsss), f3r1-2p.
- Seeds 44 and 42 per arm; the first clip of each block (-w) is a warm-up: timed but not kept as frames.
- Scripts: run1316.sh (the job), drive_t1316.py (the driver), chain1316.sh (one named job with a resume),
  blx04-submit.sh (lint, users-first check, the locked submit), prep1316.sh (the staging), fasth3_ab.py (the table).

## Log (PST)
- 03:17 update from the coordinator: serving's main (aca13af825f1) sharpens one-pass ErosMax/Mystic exports
  (`unsharp=5:5:0.5:5:5:0`); a cut and its base use the same raw export; the served one-pass arms also get the
  sharpened export for the rows set beside the chat's and Console's figures.
- 03:19:00 chain a (label srv) submitted blx04 job 720 (`run1316.sh srv 570`); it started 03:27:53 behind serving's
  job 718 and job 719 of task 1318 (8.9 min in line).
- measure1316.py (export / rows / pair / crops) and post1316.sh (CPU steps of one label) written; the Console clips
  ttc-s44/42/43 are measured in /home/smarton/fasth3/private/stream-cuts/rows.jsonl. Console's hedgehog moves by frame 8
  (arms up, eyes open): its head-move and fur-window rows show that motion, not a fault; brightness, the two still
  windows, the whole-frame shares and perframe.py are the rows that compare.
- 03:27:53-03:36 blx04 job 720 (label srv) ran clean, exit 0. Warm clips, seed 44 / 42, seconds per clip from the
  job's own timers: served 9.88 / 10.07, served-repeat 10.00 / 10.10 (mean of four 10.01 s; parts: text 0.37,
  picture 0.17, forwards 7.68, sound 0.38, decode 1.29, residue 0.08); two passes 4+1 8.05 / 8.05; 3+1 7.53 / 7.53;
  4+2 9.90 / 9.92; one pass 3 forwards 8.68 / 8.12. Served and served-repeat frames are bit-identical.
- 03:38 update 3 from the coordinator (user msg 3172, order o496): perframe.py and bands.py were fixed at 02:50 PST
  (true units; sha256 b0b87a0e... and 63c6423e...); Console LightX2V row 1.37 / 1.48 / 1.41 at frames 8 / 24 / 120,
  line to reach 1.40; the stream path is one pass, 4 Euler forwards, export sharpen 0.5 (my base cell); a non-stream
  10 s first+last-frame job on f302 takes two passes 4+3; the chat's stream clips are cb/b1/sem-s4x.mp4. LIST.txt
  carries its time on line 1 and is named in a `LIST:` note.
- 03:39-03:44 chain b (label sol: Sol load + H3_VAE_TILE_OVERLAP=32) = blx04 job 722, exit 0, under 3 min in line.
  Seconds per clip, seed 44 / 42: overlap 32 alone (dddd) 9.76 / 9.82; + ddds 9.33 / 9.32; + ddss 8.72 / 8.74;
  + dsss 8.41 / 8.20; + two passes 4+1 7.79 / 7.70; + two passes 3+1 6.88 / 7.02. A Sol forward 1.38 s against
  1.88 s dense; decode 1.11 s against 1.29 s.
- Post steps, all detached from run 4801: `post1316srv` (post1316.sh srv: exports, rows, pairs, perframe, bgstab),
  `vb1316srv` (fasth3-score --list vb/list-srv.txt), `post1316b` (post2.sh: waits for post1316srv, then post1316.sh
  sol, the VBench list of the sol clips, perframe and rows of the chat's ttc/sem/soe/em4 clips, crops sheets,
  table1316.py -> TABLE-CUTS.txt and index.html, once before and once after the VBench wait).
  First table: /home/smarton/fasth3/private/stream-cuts/log/table1.done exists. Final: post1316b.rc in the run folder.
- Rule's rows so far (srv arms, raw export, background rows open): every srv cut misses row 1 (head) or row 2 (fur
  window) on at least one seed; the still-pixel flicker, brightness and whole-frame detail rows favour the two-pass
  arms. Open: my clips read 6-7 levels darker than the start picture from frame 0 on, the chat's sem clips about 1-3.

## Next step (if this run ends before the table)
1. `tail -n 12 <run folder>/post1316b.log`; `cat /home/smarton/fasth3/private/stream-cuts/log/table.err`.
2. Read /home/smarton/fasth3/private/stream-cuts/TABLE-CUTS.txt sections A-E (120 lines a call), check index.html
   and crops-s44.jpg / crops-s42.jpg exist. If the table is missing, run
   `python_env/bin/python -I tt-project/t1316/table1316.py <result folder> /home/smarton/fasth3/data/t1316/out <result folder>/index.html`.
3. Update LIST.txt (time on line 1, measured seconds of jobs 720 and 722, verdicts, what to land first), write a
   `ttp note` starting `LIST:`, `ttp obligation receipt o497 "<files>"`, then result.json (cells: ranked-list, served,
   served-repeat, top-cut-1, top-cut-2, top-cut-3, best-stack, console-row; no_push).

## 03:57 PST 12-05: state at the first hand-off (waiting on the measure)
- Brightness against the chat's served `sem` clips: serving lifts ErosMax and old-Eros start-picture clips with ToneHold
  (serving's main aca13af825f1, `ltx_server/h3.py` 1115-1161: frame 0's offset from the picture plus the drift over the
  next 16 frames, held for the clip, at most 12 levels). This driver's clips are the tree's own output, without it and
  without the export sharpen, so they read -6 to -7.5 levels where `sem` reads -1.0 / -2.7. Cut and base share it.
- Serving sets `H3_SOL_ATTN=0` for the Eros files and the ErosMax modes (OFF_ENV, h3.py 154-156): the Sol cuts need the
  Sol load there plus `H3_SOL_DENSE_STEPS_JOB` per request. Not measured on old Eros (job 722 ran v1t only).
- LIST.txt section 0 now holds both jobs' seconds and the verdicts of the srv arms (all MISS by the rule's letter: head
  row on seed 44 for the two-pass arms, fur window rows; one pass 3 forwards loses detail).
- Detached: `post1316b` (post2.sh) started the sol post step at 03:55:44 PST: exports, rows, pairs, perframe, bgstab of
  12 pairs, then crops, the table and the page; marker `/home/smarton/fasth3/private/stream-cuts/log/table1.done`;
  then it waits for the two VBench lists and writes the table again (`post1316b.rc`).
- Next: the "Next step" section above.

## 05:05 PST 12-05: final (hand-off done, no_push)
- Table final: /home/smarton/fasth3/private/stream-cuts/TABLE-CUTS.txt (04:45 PST, sections A-E, all 12 arms x 2 seeds, VBench in).
  List final: /home/smarton/fasth3/private/stream-cuts/LIST.txt (05:05 PST; ANSWER block first, then the measured ranked list).
- Clip now 10.01 s (one-pass stream path, 4 Euler forwards, host load 96-98), target 8.0 s, gap 2.01 s.
- Passed on both seeds: decode overlap 32 (`H3_VAE_TILE_OVERLAP=32`, load env), 0.22 s, clip 9.79 s.
- Reaches 8.0 s: two passes 3 small + 1 full 7.53 s (6.95 s with overlap 32 measured; 7.31-7.35 s by parts, the rest is host load 80
  against 95). MISS by the letter: seed 44 head row (21.0 px against 14.9, pulse 10.4 px) and fur edge at frame 6; seed 42 passes.
  Update 3 of the spec: "seed 44 misses by the letter; the 10-seed row follows from the head-dip rate task" (task 1324). No new job.
- Miss on both seeds: Sol on late forwards (still-pixel flicker sign 0.50 -> 0.75-0.77), one pass at 3 forwards (detail down).
- Correction to these notes: the two-pass arms ran `MINIMAX_H3_SAMPLER=lcm` (drive_t1316.py ARMS: "2p": "lcm"), as serving's
  TWO_PASS_ENV sets it; the one-pass arms ran Euler.
- Extra CPU step at 04:50 PST (harness/bin/fasth3-cpu): the 3+1 and 4+1 two-pass clips exported again with serving's sharpen
  (`measure1316.py export ... --sharp`) into /home/smarton/fasth3/private/stream-cuts/extra-sharp2p/, measured with the chat's
  perframe.py (sha256 b0b87a0e409b9696): detail at frames 8 / 24 / 120 1.34-1.49 / 1.62-1.71 / 1.69-1.70 for 3+1 (raw
  0.84-0.92 / 0.98-1.03 / 1.02-1.03). Serving drops the sharpen on two-pass jobs today (h3.py:1782 at aca13af825f1).
- Serving's two-pass route at aca13af825f1 is 8 + 3 and excludes stream clips (h3.py 330-343, 360, 378-393): 3 + 1 on streams
  needs a change there. `H3_VAE_TILE_OVERLAP` is in f08d45a1ebf1, d38be857ad21 and 1f60777b73a1 (pipeline_minimax_h3.py:1245-1247).
- Data folder /home/smarton/fasth3/data/t1316 kept for the follow-ups (lossless frames; change-ledger #7345 with its undo).
- Nothing pushed, nothing changed on a serving box, no person has watched a clip.
