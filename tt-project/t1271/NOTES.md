# Task 1271 notes: cause of the two-pass head dip (ErosMax 4 small + 2 full)

State file of the task. Read only this after a compact. Times PST. Nothing lands from this task (no_push).
Output folder: /home/smarton/fasth3/private/stream-split/dip/ (rule copy, tables, rows, crops, pairs).
Rule: tt-project/t1271/RULE-DIP.txt (committed 50a8c5bd1bba, 673ab1da17f9, before any clip was opened).

## P (answered, note 13:52 PST 12-03)
Files: dip/head.txt, dip/rows-head.json (measure1271.py), dip/shiftmap.txt, dip/lcm.txt.
- The rule's pulse figure (max move frames 1-6 minus min move frames 7-12) is confounded on these clips: the head
  really moves up by 20-24 px by frame 8-12 in every arm, so the pulse reads negative where the sink is plain.
  Reported by the rule's letter and, labelled post-hoc, as "sink" = largest downward head shift in frames 1-6.
- Sink, px (seed 44 unless said): two-pass 3+3: 22; 4+2: 14 (chain c1), 21 (c2-c4); 6+2: 10; ErosMax 8+3 start
  picture: 13 (rerun job 480: 10); Mystic 8+3 start picture: 14 (rerun 21); ErosMax 8+3 first+last: 11; ErosMax 8+3
  start picture seed 42: 0. One-pass Euler: 0-2 everywhere.
- So 8+3 on start-picture jobs has the same sink at seed 44 (both models, 2 runs each), not at seed 42. By the rule's
  letter (pulse): ErosMax 8+3 -8.6 / -7.8 px = 'no'; Mystic -1.2 = 'no', rerun +5.8 with twin +7.9 = 'both show it'.
- Scaling: sink shrinks with more small forwards (3: 22, 4: 14, 6: 10, 8: 10-13), not ordered by full forwards.
- The sink is local to the head windows (shift map: other windows 0): content motion, not a global shift.
- One-pass LCM clips (no upscaler, full size): sink 1 (4 forwards), 10 (6), 7 (8), Mystic 8: 11; Euler twins 0-2.

## C (answered, note 13:52 PST)
Named part: the LCM step's fresh-noise re-noising of all target rows, frame 0 included (scheduler.py:184-196, called
at pipeline_minimax_h3.py:4741-4746), in both passes, with the wholesale renoise at the refine start
(pipeline_minimax_h3.py:4074-4078). Not the upscaler (one-pass LCM clips without it show the sink) and not the
small-size encode. The start frame is held only by the nearly clean condition rows (4589, packing.py:54), the same
in each stage; the card's ComfyUI loop holds it the same way (comfy_extras_nodes_minimax_h3.py:183-256), so the
card's recipe likely has the sink too (assumption: no ComfyUI render exists).
Saved files cannot separate small-pass LCM, the refine-start renoise and refine-pass LCM.

## K (job 518 read; scoring under way) -- run 4637, 14:55 PST 12-03
Candidate (the single one): 4+2 with the Euler step in both passes = arm `2e` (two-pass keys, MINIMAX_H3_SAMPLER=euler;
env only, no pipeline patch). Label v1td. blx04 job 518 (the only K job): 2p-w, 2p-c1, 2p-c2, 2e-w, 2e-c1, 2e-c2
(ex4 first+last, seed 44), ended clean 14:44 PST, exit 0, not on a timeout; same start noise on all six clips; log:
2p 'sampler: lcm', 2e euler; both 4 small + 2 refine forwards ("refine pass: 2 forwards from sigma 0.861").
Records /home/smarton/fasth3/data/t1271/out/v1td/. Post-step `post1271.sh all` done (rc 0): dip/k/rows/rows-v1td.txt,
rows-k.json, dip/k/clips (4 exports), pairs, crops.
Numbers [4+2 LCM, 4+2 Euler]:
- pulse (rule): c1 +1.3 / -4.7 px; c2 +4.3 / -2.7 px -> not void, candidate under 3 px on both.
- post-hoc sink, frames 1-6: c1 14 -> 6 px; c2 21 -> 6 px. Euler c2 head shift is +6 +7 +8 +8 px at frames 6-9, so
  up to 8 px is left just outside the window (one-pass Euler: 0-2 px).
- flicker ratio: text 0.97 (c1), 1.01 (c2); leaves 0.99, 0.95 -> ok.
- head hair share f2, f4, f8: c1 0.848/0.842, 0.975/0.919, 0.795/0.868; c2 0.797/0.778, 0.745/0.790, 0.774/0.912 -> ok.
- frame 0 luma vs start picture: c1 -6.01/-6.01; c2 -5.50/-5.32 -> ok. Last frame PSNR: c1 31.33/31.12; c2
  30.73/30.38 dB -> ok. Pair (candidate against 4+2): c1 PSNR 22.16 dB, PCC 0.915; c2 22.53 dB, PCC 0.924.
- verdict record: "gone, if the look shows no new fault".
Look (done 14:50 PST): head-strip-c1/c2, frame0-c1/c2, last-c1/c2, fur-c2-f8, fur-c1-f24, contact sheets
dip/k/look/pair-c{1,2}-every22.png (every 22nd frame of both arms): no new flash, step or blur in the candidate;
per-frame mean luma of the exports (dip/k/look/yavg-*.txt): largest frame-to-frame step 0.74 (2e c2 f1) against 0.66
(2p c2 f1), so no flash or step. The head still sinks a little with Euler (visible in head-strip, less than LCM).
VBench fast dims: `ttp detach vb1271` pid 973053 (started 14:50 PST), list dip/k/rows/vbench/list-fast.txt, logs
dip/k/rows/vbench/v1td-{2p,2e}-{c1,c2}-fast.log (a `VB {json}` line each), rc state/runs/4637/vb1271.rc.
Then: candidate not worse than 4+2 -> K holds by rule; `fasth3-cpu bash tt-project/t1271/post1271.sh clean`;
`ttp note "K: ..."` with the pulse verdict and the post-hoc sink both; fill TABLE-DIP.txt's K section.
F if K holds: run the stream's two-pass split with the Euler step (MINIMAX_H3_SAMPLER=euler on the two-pass keys;
policy.sampler, policy.py:311-329; 0 code lines, or a per-pass default of about 10 lines); say that 6-8 px of sink is
left. Else 'no candidate held'. At most 2 jobs; no second candidate.

## D (T and G done; V: first picture done whole frame, joins under way on a window)
- join1271.py -> dip/join-noV.txt, dip/rows-join.json. Joins 2-4 mean, grey levels: 4+2: T -5.36, G -0.03;
  one pass 4: T -7.32, G -0.06. The driver's frame grab adds nothing. A grab of the same last frame from the export
  with ffmpeg's plain flags would be about 1.2 grey levels darker than the driver's png (accurate flags: +0.02..+0.07).
- V: vae1271.py (authors' diffusers VAE on CPU fp32; a single latent frame cannot be decoded, so the keyframe latent is
  repeated to 3 latent frames, a still; say so in D's line). The whole-frame run took 33 min a picture and held the
  CPU lock: stopped by its pgid at 14:45 PST after the first picture; its decode is saved as
  dip/vae/rows-vae-ex4-first.png: V whole frame -2.96 grey levels (head window -2.75; window 96,240,672,384: -2.42;
  PSNR 33.07 dB). So clip 1: 4+2: T -6.01 = V -2.96 + R -3.05; one pass 4: T -7.97 = V -2.96 + R -5.01.
- Joins: `ttp detach vaecrop1271` pid/pgid 805596 (started 14:47 PST), VAE1271_CROP=96,240,672,384, rows
  dip/vae/rows-vaecrop.json (rewritten per picture; order ex4-first with sampled and mode arms, 4+2 c2, 1p4 c2,
  4+2 c3, 1p4 c3, 4+2 c4, 1p4 c4), log state/runs/4637/vaecrop1271.log, rc state/runs/4637/vaecrop1271.rc. It may be
  stopped by its pgid once it has ex4-first plus c2 of each arm; say which joins V covers.
- Then: `fasth3-cpu python_env/bin/python -I tt-project/t1271/joinwin1271.py > dip/joinwin.txt` (T, G, V, R on the
  whole frame, the window and the head window; checks the window run against the whole-frame decode);
  `ttp note "D: ..."`; fill TABLE-DIP.txt's D row.

## Waiter (run 4637, started 14:53 PST)
`ttp detach waitjoin1271` = tt-project/t1271/waitjoin1271.sh: waits for state/runs/4637/vaecrop1271.rc, then writes
dip/joinwin.txt (stderr dip/joinwin.err) with joinwin1271.py, runs `post1271.sh clean` and reports result key d-join.
Log state/runs/4637/waitjoin1271.log ("WAITJOIN: join rc N", "WAITJOIN: clean rc N"), rc
state/runs/4637/waitjoin1271.rc. At 14:55 PST: vb1271 had 1 of 4 VB lines (2p c1: subject 0.9785, background 0.9868,
imaging 0.7836); vaecrop1271 had written the first picture's window decode, no rows file yet.
K note posted 14:55 PST (numbers and look pass; VBench under way); o379 progress recorded 14:55 PST.

## Draft hand-off lines (finish with the VBench and joinwin numbers)
- P: yes at seed 44, smaller than 4+2: sink ErosMax 8+3 start picture 13 px (rerun job 480: 10), Mystic 8+3 14
  (rerun 21), ErosMax 8+3 first+last 11; seed 42: 0; one-pass Euler 0-2. By the rule's pulse 'no' for ErosMax 8+3
  (-8.6 / -7.8 px; the figure is confounded by the head's real upward move). Shrinks with more small forwards
  (3: 22, 4: 14, 6: 10, 8: 10-13 px), not ordered by full forwards.
- C: as in section C above.
- K: as in section K; "gone" by the rule if VBench fast dims of 2e are not worse than 2p on c1 and c2; say the
  post-hoc sink too (14/21 -> 6 px, up to 8 px at frames 8-9 of c2).
- D: G 0 (-0.03 / -0.06); V whole frame on the first picture -2.96; R -3.05 (4+2), -5.01 (one pass 4) on clip 1;
  joins on the window and head window from dip/joinwin.txt; V is a still of 3 latent frames, authors' code, CPU fp32.
- F (if K holds): run the stream's two-pass split with the Euler step in both passes (MINIMAX_H3_SAMPLER=euler on the
  two-pass keys; policy.sampler, policy.py:311-329; 0 code lines, or a per-pass default of about 10 lines); 6-8 px
  of sink is left. A followups entry names the default-on change as a code task.
- W: no ComfyUI render of the card's recipe; small-pass LCM, the refine-start renoise and refine-pass LCM not
  separated (one candidate only); the cause of the 6-8 px left untested; V not from the device VAE and on a window
  at the joins; one seed (44), one scene (ex4), two clips per arm; VBench fast dimensions only; seconds per clip not
  measured (optimization pause).

## Final state (run 4649, 16:00 PST 12-03): the task is finished
- VBench fast dims (dip/k/rows/vbench), [4+2 LCM, 4+2 Euler]: c1 subject 0.9785/0.9789, background 0.9868/0.9866,
  imaging 0.7836/0.7828; c2 0.9785/0.9788, 0.9897/0.9900, 0.7796/0.7824. Four of six cells higher, two lower by
  0.0001 and 0.0008. K holds by the rule ("gone"); by the post-hoc sink it is reduced (14, 21 -> 6 px), not removed.
- D (dip/joinwin.txt): clip 1 whole frame 4+2 T -6.01 = G 0 + V -2.96 + R -3.04; one pass 4 T -7.97 = V -2.96 +
  R -5.00. Joins 2-4 on the window: 4+2 T -5.10 = G -0.01 + V -2.25 + R -2.84; one pass 4 T -7.32 = G -0.08 +
  V -2.29 + R -4.96. The window run under-reads V by about 0.25 (first picture: -2.17 against -2.42).
- F: the stream's 4+2 split with the Euler step in both passes (MINIMAX_H3_SAMPLER=euler, or the lcm key left out:
  policy.sampler, policy.py:319-329, picks Euler when unset); 0 code lines; 6-8 px of sink left.
- dip/TABLE-DIP.txt has P, C, the card's recipe, D, K and F filled in.
- Notes posted: K final and D (15:55 PST). Note to sulphur: 72d7dc9a5a4d5c90 (text: note-sulphur.txt in this folder,
  untracked; stored whole, 2805 characters after whitespace folding, sha256 c4277800eed1).
- o379: progress recorded 15:57 PST. No receipt: the order (fix the shimmer on the stream page) is not met by a
  cause read and a proposal; nothing is served yet.
- Data: /home/smarton/fasth3/data/t1271/jit and tmp removed 15:58 PST (the kernel cache copy; job 518 was the only
  job); out (job records, 35 MB) and src kept under change #7223 until 12-10.
- Hand-off: result.json of run 4649, status done, no_push, with the proposal as a followups entry.
