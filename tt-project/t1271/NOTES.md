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

## K (under way: blx04 job 518 queued at 14:12 PST behind 515 sulphur and 516 quad)
Candidate (the single one): 4+2 with the Euler step in both passes = arm `2e` (two-pass keys, MINIMAX_H3_SAMPLER=euler;
env only, no pipeline patch). Label v1td. Plan: 2p-w, 2p-c1, 2p-c2, 2e-w, 2e-c1, 2e-c2 (ex4 first+last, seed 44).
- Chain: `ttp detach chain1271` pid 2542077; chain1271.sh state files tt-project/t1271/chain1271.{pid,state,log,
  results,ran,done}; job 518 submitted 14:00:34 PST. Detach rc: state/runs/4621/chain1271.rc.
- Records land in /home/smarton/fasth3/data/t1271/out/v1td/ (<name>.json, .yuv, .start.png, .aud.npy).
- `ttp detach waitpost1271` pid 3010945 (waitpost1271.sh): waits for chain1271.rc, then runs
  `fasth3-cpu bash tt-project/t1271/post1271.sh all` (exports to dip/k/clips, k1271.py rows -> dip/k/rows/rows-v1td.txt
  and rows-k.json with the verdict by RULE-DIP (4), pairs and crops in dip/k/pairs, dip/k/crops). Log
  state/runs/4621/waitpost1271.log, rc state/runs/4621/waitpost1271.rc. It queues on fasth3-cpu's lock behind vae1271
  and ktest1271.
- retry_when of the 14:15 PST hand-off: `ttp detach --check .../state/runs/4621/chain1271.rc` (the chain's end, not
  the waiter's: the waiter may sit behind vae1271 on the lock). At the wake, if waitpost1271.rc is not there yet:
  see who holds the lock (ps of pids 2711414, 2871999, 3010945); post takes about 5 min once it has the lock.
- k1271.py dry run on task 1260's clips (one pass 4 stands in for the candidate; not a result): `ttp detach ktest1271`
  pid 2871999, log state/runs/4621/ktest1271.log (ends "KTEST done"), output /home/smarton/fasth3/data/t1271/tmp/ktest.
  If it failed: fix k1271.py, tp-commit, rerun `fasth3-cpu bash tt-project/t1271/post1271.sh rows` and `look`.
- At the wake: tail waitpost1271.log; check chain1271.results / .log for warnings (sampler line, forwards) and that the
  job did not end on a timeout; job failed -> quote its last 20 log lines and first error line; read the `verdict` line
  of dip/k/rows/rows-v1td.txt; Read dip/k/crops/head-strip-c{1,2}.png, frame0-c*.png, last-c*.png, fur-c*-f*.png and
  judge pair/diff videos (frames from them) for a new flash, step or blur; passes by numbers -> VBench fast dimensions
  through fasth3-score on the 4 exports; `post1271.sh clean`; `ttp note "K: ..."`; fill TABLE-DIP.txt's K section.
- If the rule's pulse and the post-hoc sink disagree for the candidate (the pulse is confounded), report both.
- At most 2 jobs; no second candidate.
- If the candidate holds: F = run the stream's two-pass split with the Euler step (MINIMAX_H3_SAMPLER=euler on the
  two-pass keys; policy.sampler, policy.py:311-329; 0 code lines, or a per-pass default of about 10 lines).
  Else F = 'no candidate held'.

## D (T and G done; V under way)
- join1271.py -> dip/join-noV.txt, dip/rows-join.json. Joins 2-4 mean, grey levels: 4+2: T -5.36, G -0.03;
  one pass 4: T -7.32, G -0.06. The driver's frame grab adds nothing. A grab of the same last frame from the export
  with ffmpeg's plain flags would be about 1.2 grey levels darker than the driver's png (accurate flags: +0.02..+0.07).
- V: vae1271.py (authors' diffusers VAE on CPU fp32; a single latent frame cannot be decoded, so the keyframe latent is
  repeated to 3 latent frames, a still; say so in D's line). First try failed on that (dip/vae/vae1271.try1.log).
  Second run: `ttp detach vae1271` pid 2711414 (started 14:05 PST; no row after 8 min), log
  state/runs/4621/vae1271.log, rc state/runs/4621/vae1271.rc, rows dip/vae/rows-vae.json (rewritten per picture;
  order: ex4-first, 4+2 c2 c3 c4, one pass 4 c2 c3 c4). If it still runs when K is read and holds the lock: it may be
  stopped by its pid once the rows it has cover at least one join per arm; say which joins V covers.
- Then: `fasth3-cpu python_env/bin/python -I tt-project/t1271/join1271.py > dip/join.txt` gives T = G + V + R
  (join1271.py prints the arm mean only when all three joins have V); `ttp note "D: ..."`; fill TABLE-DIP.txt's D row.

## Left
- dip/TABLE-DIP.txt is written with P, C, the card's recipe beside the arms and D's T and G; K section and D's V, R
  are to fill in.
- F; the note to sulphur (P, K, D in plain words, ends '[Authored by AI]', at most 4000 chars; its id = N; include the
  hint that a plain-flag ffmpeg grab of a last frame is 1.2 grey levels darker than an accurate one).
- Obligation o379: progress recorded 13:48 and 14:08 PST (next by 16:05 PST); receipt only once the deliverable is
  checked.
- Commits so far: 36cbcdb90720 (scripts and drivers), 855b7f244ceb (notes). tp-commit --check must list none of
  t1271 at the hand-off.
- result.json in the wake's own $TTP_RUN_DIR: message lines P, C, K, D, F, N, W; cells rule, p-saved, code-read,
  candidate, join-dark, note; no_push.
