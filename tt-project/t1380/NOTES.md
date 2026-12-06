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

- 18:30 PST: job 129 started (submitted 18:17:54 PST), exit 0, runtime 224.2 s, log
  /var/log/tt-device-broker/2026-12-06_021753_129.log. Three clips in out/full, warnings [], noise equal to the srv
  text clips on all three seeds. No further device job (step 4's job does not run: line 1 fails).
- 18:31 PST: two-arm table (t10/TABLE-two-arms-1831.txt); FIRST: note sent 18:37 PST.
- 18:41 PST: post step run again (t1380post2): full-fidelity clips measured, six pair videos, crops regenerated at
  original size (t10/crops/*-n4.jpg; shrunk copies t10/look/crops-*-w1900.jpg). TABLE.txt rebuilt 18:49 PST (222 lines).
- 18:50 PST: three ROWS notes sent (head window; chest fur; flicker and background), each with the head-drop rows.
- Reading: question 1 MISSES (line 1: +0.12 / +0.18 / -0.02; lines 2 to 5 hold); question 2 the switches COST
  chest-fur detail (+0.25 / +0.10 / +0.59; seed 44 carries frame 120); H3 NO CHANGE; R7 fails; H4 OURS (weak).
  Background: text-only kept_min 0.845 / 0.823 / 0.830, tree request 0.179 / 0.143 / 0.825, dense one pass (task
  1372's m1/arms.tsv) 0.543 / 0.609 / 0.559.
- 18:36 PST: VBench started detached (ttp detach t1380score; score1380.sh; logs t10/vb/*.log; done marker
  t10/vb/score.done; rc file tt-project/state/runs/4966/t1380score.rc). Two rows scored on blx04, then the driver
  sent 13 rows to exabox: Slurm job 259170 on bh-glx-110-a08u14, 21 min (CPU only, by fasth3-score, in
  tt-project/exabox/JOBS.md). A second pass scores full-s43 and full-s44.
- 19:00 PST: /home/smarton/fasth3/private/blur-textonly/ANSWER.txt written (VBENCH section still "scoring").
  Obligation progress recorded for o496 and o497 at 19:01 PST.

## Next step
1. When tt-project/state/runs/4966/t1380score.rc exists (a later run: its own run dir; check t10/vb/score.done):
   python_env/bin/python -I tt-project/t1380/table1380.py $R > $R/TABLE.txt.tmp && mv it over TABLE.txt
   (R=/home/smarton/fasth3/private/blur-textonly/t10); read the VBench section (line 153 on).
2. Replace ANSWER.txt's VBENCH section with the rows and the reading "not worse" (text-only against tree request,
   three-seed mean per dimension; full fidelity beside); write ANSWER.sha256.
3. Send the note to sulphur (draft: tt-project/t1380/sulphur-note.txt; ttp note --to sulphur "$(cat ...)"; under
   4000 chars; ends [Authored by AI]).
4. ttp obligation receipt o496 / o497 with the evidence; tp-commit --check; result.json status done with the full
   answer in `message`, the 15 cells, the exabox job record, followups (tree key for the text-only prompt and the
   step-4 shapes; matmul switches one at a time).
5. The chat message is drafted: tt-project/t1380/message-draft.md (figures checked against TABLE.txt at 19:04 PST).
   Replace @@VBENCH@@ with a **VBench** block (per arm the three-seed mean of subject, background, imaging, motion
   smoothness, and the reading "not worse" or what is worse) and @@SPEND@@ with the task's spend; it goes verbatim
   into result.json `message`. In sulphur-note.txt replace the line VBENCH_LINE with one VBench line.
- 19:04 PST: run 4966 handed off waiting on t1380score (3 of 18 rows in; exabox job 259170 ends by about 19:13 PST,
  then full-s43 and full-s44 on blx04, about 19:25 PST).
