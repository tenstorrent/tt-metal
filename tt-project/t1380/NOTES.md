# Task 1380: ErosMax start-picture clips, text-only prompt against the tree's start-frame request (order o496)

Times are PST (America/Los_Angeles). Run 4966 started 17:32 PST 2026-12-05.

## Rule (written first)
- /home/smarton/fasth3/private/blur-textonly/RULE-TEXTONLY.txt (mode 444), RULE-TEXTONLY.sha256 beside it.
- First text saved 17:36:26 PST 12-05 (its header says 17:37), sha256 8431a3982094fa10b1be665e37efc1e1f2126358026624fa14c74d43fcbf0da8.
- Dated addition appended 17:50:23 PST 12-05 (its header says 17:52; nothing above it changed): the prompt file, the
  fitted start picture, refine strength default, MINIMAX_H3_PROMPT_REUSE=0, the tree (ltx-rt head 17a93d75a765 on build
  e73131f2687c), the equal-noise proof. File sha256 now a7139751c165a6f4aaa53d0fe1be2e9061c8c76a7b573fef831378b7f60c0518.
- First clip of this task: after the first submit at 18:01 PST 12-05 (see srv.log).

## What runs
- Tree: ltx-rt head 17a93d75a765 (git archive in /home/smarton/fasth3/data/t1380/tree-17a93d75a765) on task 1140's build
  e73131f2687c (worktree tt-project/worktrees/t1140-land). Weights and kernel caches: reflink copies of task 1342's.
- Job script run1380.sh <label> <budget> <plan>; driver drive_t1380.py (copy of 1315's driver with the prompt hook of
  1342 and the noise hashes); chain1380.sh (copy of 1315's chain); chains1380.sh runs srv then full.
- Labels: srv = serving's matmul switches; full = every matmul switch at hifi4, AGMM accurate, VAE decoder HiFi4.
- Arms: tree = the tree's request (picture in the prompt, flavor fl2va, and as VAE keyframe); text = the card's request
  (prompt encode replaced by the t2va text-only one; picture as VAE keyframe alone). No request key exists in the tree.
- Recipe per request: MINIMAX_H3_SAMPLER=lcm, LOWRES_STEPS=8, LOWRES_SCALE=2/3, LOWRES_UPSCALE=learned, REFINE_STEPS=3,
  PROMPT_REUSE=0; num_inference_steps=9 (8 small forwards + 3 refine), 243 frames, 1344x768, seeds 42, 43, 44.
- Plans: srv: ex4-10-{tree,text}-s{42,43,44} (6 clips); full: ex4-10-text-s{42,43,44} (3 clips).
- Clips: /home/smarton/fasth3/data/t1380/out/<label>/<label>-ex4-10-<arm>-s<seed>.{yuv,json,aud.npy}; renders.jsonl,
  setup.jsonl there. Equal noise: json fields noise_sha256, lowres_noise_sha256, handoff, lcm_steps, keyframe_encode.
- Ledger: blx04 #7458 (data folder, ends 12-12), #7459 (private/blur-textonly, ends 12-19).

## Head-drop rider (coordinator update 18:03 PST 12-05, order o497 beside o496)
- Rule addition (lines H1-H4) saved 18:05:58 PST 12-05, before any clip (first clip file 18:15 PST). Third hash in
  RULE-TEXTONLY.sha256: 402bf17671229bc9... True save times of the earlier texts: 17:36:26 PST (header says 17:37)
  and 17:50:23 PST (header says 17:52).
- Measure: tt-project/t1380/headdrop1380.py (rows / motion), run through fasth3-cpu with python -I.
- Card read (step 3 of the rider, CPU only, done): /home/smarton/fasth3/private/blur-textonly/headdrop-card/
  (rows.json, table.txt, look jpg). Reading by H4: OURS, weak (one seed, 22 frames). ROWS head drop note sent 18:12 PST.
- Cells: rule-first, tree-request-s42/43/44, textonly-s42/43/44, textonly-fullfidelity-s42/43/44, tables, pairs,
  answer, head-drop-rows, head-drop-card-read.

## State
- 18:01 PST 12-05: chains launched detached (ttp detach t1380chains; log and rc in state/runs/4966/). Chain files:
  tt-project/t1380/srv.{log,state,ran,done}, full.{...}, all.done (written when both chains ended).
- 18:17 PST: job 127 (srv load) completed exit 0: six clips in /home/smarton/fasth3/data/t1380/out/srv, warnings [].
  Equal noise proven on seeds 42, 43, 44 (request draw keyframe/video/audio, refine draw video/audio, low-res rows
  in and out, hand-off noise, 22 LCM generator hashes, keyframe encode rows: all equal tree against text; latents differ).
  Seconds per clip (timed clips, seeds 43 and 44): tree 14.48 / 15.03, text 14.23 / 14.14.
- 18:17 PST: job 129 (full-fidelity load, three text clips) submitted, queued behind task 1372's job 128.
- 18:22 PST: post step started detached (ttp detach t1380post; tt-project/t1380/post1380.sh, safe to run again).
  Results: /home/smarton/fasth3/private/blur-textonly/t10 (clips, pf-fur, pf-chest, first, dark, bgkept, headdrop.json,
  motion.json, rows.jsonl, crops, pairs, pairs.jsonl, TABLE.txt, post.done).

## Next step
1. When post.done exists: write/run table1380.py -> TABLE.txt; FIRST: note; ROWS note (BOX/MARGIN, Console's row, H3).
2. When tt-project/t1380/all.done exists: rm t10/post.done, run post1380.sh again (it adds out/full's clips), table
   again, question 2 of the rule, equal noise of full against srv text clips.
3. VBench: fasth3-score --list on the raw exports (fast dimensions first). PSNR/PCC from t10/pairs.jsonl.
4. Read by the rule (questions 1, 2, H3, R7); the 2x crop look; step 4 only if all five lines hold; ANSWER.txt;
   obligation receipts o496/o497; result.json (cells list above).
