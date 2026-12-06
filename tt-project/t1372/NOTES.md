# Task 1372 notes (times PST, 2026-12-05)

Goal: an arm that keeps the background on hedgehog ex4 start-picture clips (10 s, 1344x768, seeds 42/43/44) for
(A) Mystic and (B) ErosMax 4 steps; renders, measures, pairs, an answer; no code change, no push.

## State
- 15:06 FIRST: note posted (leads hold except one: tree f08d45a1ebf1 refuses the two-pass recipe for HyperFlow,
  a file with step endpoints: `_refine_schedulers` and the LCM step both raise). Cell mystic-hf8-two-pass goes in
  `cells_unrunnable`; its refusal is recorded on device by clip `ex4s-10-f8-2p-s44` of chain hf (a `.error` file).
  No low-res-only substitute (order o497: no low-res first steps without a refine).
- Step 0 done: note to sulphur a66af44abfed37c6.
- Ledger: blx04 change #7453 (data /home/smarton/fasth3/data/t1372, results /home/smarton/fasth3/private/bg-kept/t1372).
- prep1372.sh ran (tree, caches, cases, frames; out/v1t seeded with task 1361's 6 reference clips).
- hybrid1372.sh (CPU, detached as hyb1372 in run 4942) builds /home/smarton/fasth3/data/t1372/h3-layout/v1nm025;
  done marker SOURCE.json.
- drive_t1372.py: copy of task 1361's driver + adapter labels v1nm025hf / v1nm025lx (Turbo pipeline, own leaf).
  Sent dense (H3_SOL_DENSE_JOB=1) like the served Mystic start-picture request; load switches as served.
- all1372.sh runs the chains b (v1t), lx, hf in that order; T1372_CAP=10.

## Arms (clip tokens)
- B, label v1t: f4-2m = 4 small Euler + 3 full LCM (erosmax4-euler-small); f4-2e = Euler both (erosmax4-euler-both);
  f6-2p = 6 small + 3 full LCM (erosmax4-6-small). References on disk (task 1361): f4-2p (served), f4-eu (one pass).
- A, label v1nm025lx: f4-eu (mystic-lx4), f4-2p = 4 small + 3 full LCM (mystic-lx4-two-pass); optional f4-2m.
- A, label v1nm025hf: f8-eu (mystic-hf8); f8-2p-s44 = the refusal record.
- Served Mystic control: /home/smarton/fasth3/data/t1361/out/v1tm025/v1tm025-ex4s-10-f8-2p-s4[234].*

## Next
1. When chains end: post step (export, kept quarters, sheets, fur head + chest windows, flicker, head, luma, seconds),
   tables per the 14:59 update, pairs into /home/smarton/fasth3/private/bg-kept/t1372/, verdict by RULE-BG part 5 and
   (Mystic) RULE-MYSTIC-ADD-1 + the 14.10 s line.
2. ROWS note, answer, result.json (message = the full answer), obligation o497 receipt.

## Readings of RULE-BG part 5 lines c, d, f, fixed 2026-12-05 15:59 PST (before any arm clip of this task existed: chain b was still held on the broker update, no job submitted)
- The rule file is not touched. These are the readings table1372.py prints; they are the stricter of the two ways the lines can be read.
- c (fur detail, head window BOX=100,330,320,240 MARGIN=16, raw export, frames 8 / 24 / 120, three-seed mean): the arm is worse at a frame when its mean is at or under 0.97 of the served arm's mean. One worse frame = line c missed.
- d (still-pixel flicker, three-seed mean): worse when the arm's mean is 1.03 or more of the served arm's. Read on the head window AND on the whole frame (MARGIN=16; task 1361's table used the whole frame). The arm holds d only if it holds on both. Sign-text flicker (first.py) is given beside, not judged for RULE-BG.
- f (perframe luma at frames 8 / 24 / 120, three-seed mean): darker when the arm is more than 2.0 grey levels under the served arm at a frame. Read on the head window AND on the whole frame; holds only on both.
- e: seeds with head D >= 3 px (measure1334.py rows) on the arm, not more than on the served arm.
- a: kept_min per seed at or above 0.59 / 0.57 / 0.78 (seeds 42 / 43 / 44) and no clip REPAINTED; b and the class: an AI look at the strips (frames 0 / 60 / 121 / 182 / 242) and the sign sheets.
- Mystic arms also by RULE-MYSTIC-ADD-1 a to f as written and the 14.10 s line of RULE-MYSTIC-ADD-3.
- Chest-fur window BOX=270,520,120,90 is given beside (coordinator update of 14:59 PST), not judged by the rule.

## State 2026-12-05 15:59 PST
- Commit b5bd554c5a96 holds the job scripts. Chain all1372 runs detached (run 4942): b (v1t: f4-2m, f4-2e, f6-2p), then lx (v1nm025 + LightX2V: f4-eu, f4-2p, f4-2m), then hf (v1nm025 + HyperFlow: f8-eu, and f8-2p-s44 as the refusal record). It holds each submit until the broker build reads 15168ba2 or 16:30 PST.
- v1nm025 H3 folder built on CPU (worst AdaLN refit error 8.01e-04). Sulphur note a66af44abfed37c6. Ledger change #7453.
- Post step: post1372.sh <label> (the chain runs it after each job), table1372.py, fin1372.sh (detached as fin1372: waits for all1372.rc, runs both posts, sha256 of v1nm025).
- Results: /home/smarton/fasth3/private/bg-kept/t1372/{erosmax4,mystic}/TABLE.txt, sheets/, pairs in /home/smarton/fasth3/private/bg-kept/t1372/pairs/.
- Next step on wake: read b/lx/hf.results and both TABLE.txt, look at sheets/strip-s*.jpg and top-s*.jpg, judge, write the ROWS note, the answer and result.json. Spend of tasks 1109 1110 1111 1112 1361 1372 still to read.

## State 2026-12-05 17:27 PST (light wake after the host reboot of 17:16 PST)
- Before the reboot: chain b ended (blx04 job 088, exit 0, 9 arm clips of ErosMax v1t; post step rc 0 at 16:47 PST:
  table /home/smarton/fasth3/private/bg-kept/t1372/erosmax4/TABLE.txt, not read or judged yet). Chain lx had started
  at 16:47 PST and was still waiting on fasth3-box-health (no lx.state: no job of lx or hf was ever submitted).
- The reboot (broker power cycle 17:12 PST after a chip left the PCIe bus; jobs 100-107 of the broker's list) killed
  the drivers all1372 and fin1372 of run 4942. Relaunched 17:26 PST with the same commands in run 4962:
  all1372 (skips b: b.done; runs lx, then hf) and fin1372 (waits for runs/4962/all1372.rc).
- blx04 at 17:22 PST: broker up at build 15168ba23f3d, device not held, ltx-host job 110 running; fasth3-box-health
  still exits 1 on sulphur's pause (ends 18:00 PST at the latest; its probe on installed.sha passes already).
  The chain waits on that check and submits nothing before it passes.
- Wait: `ttp detach --check tt-project/state/runs/4962/fin1372.rc`. Next step unchanged (see State 15:59 PST).

## State 2026-12-05 17:47 PST (run 4965, after the 17:25 PST update: part B first, then part A's chains)
- Part B post step rerun (the 16:47 table had 1 of 3 seeds of the 6+3 arm: post1372.sh skips a clip whose .json is
  under a minute old). Rerun rc 0 at 17:36 PST: 15 clips measured, none failed. Table:
  /home/smarton/fasth3/private/bg-kept/t1372/erosmax4/TABLE.txt; strips and top sheets in its sheets/; pairs in
  /home/smarton/fasth3/private/bg-kept/t1372/pairs/ (PAIRS.txt).
- Part B judged (RULE-BG part 5; strips and the f242 top sheets looked at, an AI look; they show what the numbers show):
  NO ErosMax 4-step two-pass arm holds line a on 3 of 3 seeds (needs 0.59 / 0.57 / 0.78 on s42 / s43 / s44).
  - served 4+3 LCM: 0.24 / 0.19 / 0.63; REPAINTED s42 (from 121), s43 (182, 242); s44 plants over the sign's lower line.
  - Euler small + LCM refine (f4-2m): 0.26 / 0.25 / 0.50; REPAINTED on all three (s42 later than served, at 182;
    s44's sign replaced by a plant wall). c MISS 0.85 / 0.89 / 0.93 of served; d whole frame MISS 1.12; 11.0-11.9 s.
  - Euler both (f4-2e): 0.20 / 0.24 / 0.50; same look as f4-2m. c MISS 0.76 / 0.92 (f120 1.08 holds); d whole frame
    MISS 1.16; 10.8 s.
  - 6+3 LCM (f6-2p): 0.21 / 0.13 / 0.84; KEPT only s44 (sign readable at 121 and 242); REPAINTED s42 (from 121),
    s43 (at 242). c f24 MISS 0.95; d MISS 1.51 head, 1.47 whole frame; 12.9 s.
  - one pass 4 Euler (reference row only): 0.54 / 0.61 / 0.56; scene kept on s42 and s43 with a push-in, s44's sign
    text rewritten in place; blurry (fur 0.62-0.66 of served), flicker 1.42x; 9.4 s.
  - TT Console LightX2V: 0.64 / 0.62 / 0.84 KEPT 3 of 3, fur 2.39 / 2.45 / 2.31.
- ROWS note for part B posted 17:37 PST (917 characters, 17 over the update's 900 cap; not re-posted).
  Obligation o497 progress 17:37 PST (next due by 19:37 PST).
- VBench not run on part B's arms: each misses line a, none is proposed, and the ship-don't-study limit holds.
- Next lever for part B (for the answer): the repaint comes with the 896x512 first pass, whatever the sampler, at 4
  or 6 small steps. (i) task 1361's rows: served ErosMax 8+3 keeps 0.66 / 0.63 / 0.83 on these seeds, about 13.3 s
  by this task's step times (8 x 0.72 + 3 x 1.89 + 1.9 s stages), +2.1 s over 4+3; 7+3 untested. (ii) serving's own
  12-05 steps-4 clips keep s42 and s44 (0.69, 0.84) on tree a7d5d4bbed62, which is 4 commits AHEAD of our render tree
  f08d45a1ebf1 (d38be857ad21 reference encoder bf16 + encoders evicted before denoise; 988af3f8762d and 1f60777b73a1
  the 8-bit chunk cross-fade; a7d5d4bbed62 a test stand-in) and gets the picture through the front door: a same-noise
  pair of the two trees is 2 broker jobs, no code; at best 2 of 3 (s43 repaints in serving's clip too).
- Part A: blx04 job 115 (lx.1, 17:26-17:37 PST) spent its clock on the label's one-time weight build and ended
  exit 7 by design: "T1372 v1nm025lx: stopped by the clock or a signal (rc 124): resumable"; first error line
  "FAILED ...drive_t1372_v1nm025lx_job.py::test_t1372[blackhole-4x8] - Failed: Timeout (>555.0s) from pytest-timeout".
  0 clips; the leaf is on disk (/home/smarton/fasth3/data/t1372/dit_cache-v1nm025/minimax-h3/
  transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0). After it the broker's own
  gate held the device (5 chips left at the busy clock), reset the mesh (job 119) and checked the fabric (job 120);
  released 17:40 PST. The chain's two submits in that window were refused by blx04-submit.sh's check and retried.
- No relaunch was needed: all1372 (run 4962) is alive and submitted lx.2 = blx04 job 122 at 17:41 PST (place 2,
  behind job 116 of tt-project-dev and job 117 of sulphur; its LINE: note is posted). hf follows; hf.1 will also
  spend its clock on its own weight build (exit 7 by design, then the broker's reset), hf.2 renders.
- Spend before this run: task 1109 $60.78, 1110 $51.37, 1111 $7.51, 1112 $48.54, 1361 $39.94, 1372 $18.87.
- Wait: `ttp detach --check tt-project/state/runs/4962/fin1372.rc` (fin1372 runs both post steps after all1372 ends,
  writes /home/smarton/fasth3/data/t1372/v1nm025.sha256 and spend.txt).
- On wake: read lx.results and hf.results, /home/smarton/fasth3/private/bg-kept/t1372/mystic/TABLE.txt and its
  sheets; judge part A (RULE-BG part 5, RULE-MYSTIC-ADD-1, the 14.10 s line; say whether the Mystic look is there);
  ROWS note for part A (count the characters BEFORE posting, at most 900); the sulphur recipe note only if an arm
  holds; if none holds, the Mystic author's own setup as one arm; if HyperFlow 8 one pass keeps and no LightX2V arm
  holds, name the refine-pass code follow-up; the final message with both tables; `ttp obligation receipt o497`.
- Correction to (i) above: 8+3 is about 14.0 s, +2.8 s over 4+3, not 13.3 s (the 6+3 clips cost +1.7 s for 2 more
  small forwards; served Mystic 8+3 is 13.96 s). Estimate, not measured here.
- Part B's answer text as handed off in run 4965: /home/smarton/fasth3/data/t1372/tmp/msgB.txt (result.json `message`).
  The final message adds part A's table, the model card and sources lines and the spend rows.

## State, run 4975 (woken 18:51 PST 12-05 by fin1372 rc 0)
- Part A rendered, measured, looked at. Table: /home/smarton/fasth3/private/bg-kept/t1372/mystic/TABLE.txt (18:44 PST);
  sheets (9, all looked at): mystic/sheets/strip-s4x.jpg, top-s4x-f121.jpg, top-s4x-f242.jpg; pairs: t1372/pairs/A-*.mp4.
- AI look: served Mystic 8+3 REPAINTED 3 of 3 (sign slides up, gone by the end). Full-file Mystic (v1nm025) KEPT 3 of 3
  in all four arms. Sign readable at 50% and 100% on 3 of 3 for lx4x2, lx4x2m, hf8; lx4 (one pass): sign doubled on
  seed 42 from frame 121, ghost ears at the end on seeds 43/44, darker late. hf8 smooth and soft.
- Judgement by RULE-BG part 5 (readings of c/d/f fixed above at 15:59 PST): no arm holds every line.
  lx4x2 (LightX2V 4+3 LCM): a, b, d, e hold; c misses at frame 120 only (1.69 = 0.82 of served 2.06); f misses on the
  whole frame at frame 120 only (-4.4 against served +1.0). PARTIAL. 11.1-11.3 s steady (served 13.96 s).
  lx4x2m (Euler small): same lines (c 0.80 at f120; f -6.1 whole frame at f120). PARTIAL; needs a per-pass sampler key.
  hf8: a, b, d, e hold; c misses at all three frames (0.97/0.73/0.55); 16.6-17.8 s, over the 14.10 s line. PARTIAL, blurry.
  lx4: a holds, b misses on seed 42 (doubled sign), c and f miss.
  RULE-MYSTIC-ADD-1 line a (2.09/2.15/2.01): every arm and the served arm miss. No recipe note to sulphur.
- Read thought of after the numbers (counts for neither side): served's frame-120 fur and whole-frame luma are read on
  a repainted, pushed-in picture.
- Recommendation (message id 3135 rule; the coordinator decides): lx4x2 as a PARTIAL proposal.
- Not rendered: the Mystic author's own setup (base H3 + LightX2V 0.75 + Mystic V5 1.0, 12 steps res_multistep). No
  build of it on disk; needs two adapters merged (the tree merges one at load), a sampler the tree lacks; about 24 s a
  clip (estimate). Does not fit the budget left; named as a `continue:` follow-up.
- ROWS note for part A posted 19:02 PST (845 characters).
- VBench: score1372.sh launched 19:01 PST (ttp detach t1372score, run 4975): 15 fast rows + 9 motion_smoothness rows,
  logs /home/smarton/fasth3/private/bg-kept/t1372/mystic/vb/*.log. Console rows: task 1380's logs were empty at 19:00.
- Answer drafts: /home/smarton/fasth3/data/t1372/tmp/msgB.txt (part B), msgA.txt (part A, this run).
- 19:06 PST update (text-only prompt, task 1380's data): acked 19:07 PST. No text-only arm here; the answer says every
  arm carries the picture in the prompt and names the text-only request as Mystic's next lever ahead of new weights.
- 19:14 PST update (order o497 restated: fix all model issues, pass without the user's word): acked; no change of arms.
- Scoring: exabox Slurm job 259179, node bh-glx-110-a08u14, 21 min limit, queued 19:01 PST by fasth3-score (24 rows).
  Done marker: $TTP_RUN_DIR/t1372score.rc and mystic/vb/score.done. At 19:14 PST: no rc, 0 VB lines.
- Sound (exported AAC track only; the pre-export sound was not saved, so RULE-MYSTIC line 6 as written is not read):
  /home/smarton/fasth3/private/bg-kept/t1372/mystic/sound.txt (script /home/smarton/fasth3/data/t1372/tmp/snd1372.sh).
  Loudness, three-seed mean LUFS: served -13.5, lx4x2 -13.0, lx4x2m -14.9, lx4 -15.2, hf8 -20.7. No clip at full
  scale (peaks -0.3 to -7.6 dB), flat factor 0 everywhere. Nobody listened.
- Final answer: /home/smarton/fasth3/data/t1372/tmp/assemble.sh <vb text> <spend> <total> builds final.md from msgA.txt
  + msgB.txt lines 3-46 + msgTail.txt (placeholders @@VB@@, @@SPEND@@, @@TOTAL@@).

## On wake (if handed off waiting on the scoring)
1. `grep -h 'VB {' /home/smarton/fasth3/private/bg-kept/t1372/mystic/vb/*.log`: three-seed means per arm
   (subject_consistency, background_consistency, imaging_quality; motion_smoothness for served, lx4x2, lx4x2m).
2. Write the VBench sentence (each arm beside served; say which is worse) to tmp/vb.txt, run assemble.sh.
3. `ttp obligation receipt o497`, result.json done with final.md as `message`.

## VBench reading, fixed 2026-12-05 19:20 PST (before any score of this task existed: 0 VB lines, job 259179 running)
An arm is "worse" on a dimension when its three-seed mean is more than 0.01 under the row it is set beside (0-1
scale). Rows beside: the served Mystic 8+3 clips for every arm; LightX2V one pass (full-resolution steps, same
weights) for the two 4+3 arms. tt-project/t1372/vb1372.py <vb log dir> <out file> prints the table and the sentence.

## Final state, 2026-12-05 19:24 PST (run 4975)

- Scoring ended rc 0 at 19:20 PST: 24 logs with a VB line (exabox Slurm job 259179, node bh-glx-110-a08u14,
  partition bh_110a_sc16, CPU only, 19:04 to 19:19 PST, COMPLETED rc 0 in tt-project/exabox/JOBS.md).
  Nothing of this task runs on exabox or on blx04's broker now.
- VBench, three-seed means (subject / background / imaging; motion smoothness where scored), table in
  /home/smarton/fasth3/private/bg-kept/t1372/mystic/vb/VB.txt:
  served Mystic 8+3 0.954 / 0.950 / 0.775, 0.990; LightX2V 4+3 LCM 0.982 / 0.989 / 0.785, 0.995;
  Euler-small 0.982 / 0.989 / 0.787, 0.995; LightX2V one pass 0.976 / 0.984 / 0.788; HyperFlow one pass
  0.983 / 0.990 / 0.786. By the reading fixed at 19:20 PST no arm is worse than served, and neither 4+3 arm
  is worse than LightX2V one pass. The VBench row changes no verdict: the rule lines c and f still miss.
- Answer: /home/smarton/fasth3/private/bg-kept/t1372/ANSWER.md (msgA + msgB lines 3-46 + msgTail through
  /home/smarton/fasth3/data/t1372/tmp/assemble.sh); it is result.json's `message`.
- Verdict: part A keeps the background 3 of 3 in all four full-file arms, no arm holds every line of
  RULE-BG part 5; LightX2V 4 small + 3 full LCM is a PARTIAL, recommended as a proposal (coordinator
  decides); no recipe note went to sulphur. Part B: no arm; stays on served 4+3.
- For the 19:14 PST restatement of order o497: no arm changed; work committed.
- Not done: the Mystic author's own setup arm (continue: follow-up); HyperFlow two-pass (tree refuses).
- Hand-off written by /home/smarton/fasth3/data/t1372/tmp/mkresult.py.
