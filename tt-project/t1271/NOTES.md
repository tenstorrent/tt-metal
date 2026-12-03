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

## K (under way)
Candidate (the single one): 4+2 with the Euler step in both passes = arm `2e` (two-pass keys, MINIMAX_H3_SAMPLER=euler;
env only, no pipeline patch). Label v1td. Plan: 2p-w, 2p-c1, 2p-c2, 2e-w, 2e-c1, 2e-c2 (ex4 first+last, seed 44).
- Chain: `ttp detach chain1271` pid 2542077; chain1271.sh state files tt-project/t1271/chain1271.{pid,state,log,
  results,ran,done}; job 518 submitted 14:00:34 PST (queued behind 514, 515, 516).
- retry_when: /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/4621/chain1271.rc
- Records land in /home/smarton/fasth3/data/t1271/out/v1td/ (<name>.json, .yuv, .start.png, .aud.npy).
- After the job: `bash tt-project/t1271/post1271.sh` (exports to dip/k/clips, runs k1271.py: rows, verdict by
  RULE-DIP (4), pairs and crops in dip/k/pairs, dip/k/crops), look at the crops, `ttp note "K: ..."`.
- If the job fails: quote its last 20 log lines and first error line. At most 2 jobs; no second candidate.
- If the candidate holds: F = run the stream's two-pass split with the Euler step (MINIMAX_H3_SAMPLER=euler on the
  two-pass keys; policy.sampler, policy.py:311-329; 0 code lines, or a per-pass default of about 10 lines).

## D (T and G done; V under way)
- join1271.py -> dip/join-noV.txt, dip/rows-join.json. Joins 2-4 mean, grey levels: 4+2: T -5.36, G -0.03;
  one pass 4: T -7.32, G -0.06. The driver's frame grab adds nothing. A grab of the same last frame from the export
  with ffmpeg's plain flags would be about 1.2 grey levels darker than the driver's png (accurate flags: +0.02..+0.07).
- V: vae1271.py (authors' diffusers VAE on CPU fp32; a single latent frame cannot be decoded, so the keyframe latent is
  repeated to 3 latent frames). First try failed on that (dip/vae/vae1271.try1.log). Second run: `ttp detach vae1271`
  pid 2711414, log state/runs/4621/vae1271.log, rc state/runs/4621/vae1271.rc, rows dip/vae/rows-vae.json.
- Then: `fasth3-cpu python_env/bin/python -I tt-project/t1271/join1271.py > dip/join.txt` gives T = G + V + R;
  `ttp note "D: ..."`.

## Left
TABLE-DIP.txt in the dip folder; F; the note to sulphur (P, K, D; id = N); obligation o379 progress (every 2 h; last
13:48 PST) and receipt once the deliverable is checked; tp-commit of t1271 files; result.json.
