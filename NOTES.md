# task 1388 notes (times PST)

## Done
- Code: commit 8f7435b42188 on origin/ltx-rt 2e9396fa9340 (refine pass for PDD files). 5 CPU tests pass
  (state/runs/4994/out/clip-4.log); new test fails on base with the old ValueError. Ponytail review: pass.
- Rules: RULE-2P.txt written 20:48 12-05 before any clip (private/blur-olderos/).
- Job 179 (chain c1388q3, 21:03-21:16 12-05): 12 clips, one load, head 8f7435b42188. Arms a31, b41, tx, sv on
  seeds 42/43/44. Old Eros two passes ran (refine nodes [31, 32], sigma 0.279): landing condition (ii) holds.
- Served latents equal task 1357's on all 3 seeds; frames differ (decode commit 97b1dfc1ca7c came after
  task 1357's tree). Served side in rows = this job's own sv clips.
- Seconds a clip (2 timed): a31 6.75, b41 7.09, tx 9.13, sv 9.34 (host load1 48-78).
- Job 183 (chain c1388vb, ErosMax 2p4 s42 on base tree) ended clean 21:23. vh (head) follows.

## Running (detached, run dir state/runs/4994)
- first1388 (chains q3 -> vb -> vh; marker tt-project/t1388/first1388.done).
- post1388 (rows, exports, scoring list; arms "a31 b41 tx", seeds 42-44; log post1388.log, rc post1388.rc;
  ends with twopass/log/post-q3.done).

## Next
1. Read twopass/TABLE-{a31,b41,tx}.txt (capped), sheets; write look-<arm>.json; rerun tables.
2. Post ROWS olderos-2p-3seeds and ROWS olderos-textonly.
3. Better arm by RULE-2P; add sv seeds 45-51 to its q10 plan in first1388.sh; run q10a|q10b detached;
   post loop with POST_SEEDS 42-51; ROWS olderos-2p-10seeds.
4. vb vs vh latent hash (landing condition i); slop; checks; -land branch; ttp push --detach.
5. result.json (message = the deliverable), obligation receipts o496/o497.

## Recipe keys (old Eros two passes)
request: MINIMAX_H3_LOWRES_STEPS=3|4 (= forwards) MINIMAX_H3_LOWRES_SCALE=2/3 MINIMAX_H3_LOWRES_UPSCALE=learned
MINIMAX_H3_REFINE_STEPS=1 MINIMAX_H3_REFINE_DENOISE=0.1; load: MINIMAX_H3_LOWRES_UPSCALER=<upscaler file>.
