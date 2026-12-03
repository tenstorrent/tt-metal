# task #1243 notes (ErosMax sign-text wobble against MINIMAX_H3_DYNAMIC_LENGTH)

State at 10:44 PST 2026-12-03: finished (run 4566). Nothing runs, nothing waits.

## Done
- RULE-DL.txt written and committed before any clip (26637b3d2b42).
- Values read (file:line in the hand-off): our ltx-rt default on the 4x8 mesh is 1 (dynamic length), tt-metal main's is 1,
  serving sends 0 (ltx-server release f5249e447, ltx_server/config.py:2203).
- Existing clips measured with chat-run/first.py (all at the value 0, same noise 3cf73970d8b8d41b):
  task #1230's 6 forwards: sign text 0.46, leaves 0.29; 4 forwards: 0.46 / 0.34; blx04 job 155's clip: 0.90 / 0.60.
- Scripts: drive_t1243.py, run1243.sh, prep1243.sh, blx04-submit.sh, chain1243.sh, all1243.sh (the three jobs),
  post1243.sh (exports, measures, pairs, stills, table), look1243.py, rows1243.py, after1243.sh (waits, then post).

## Jobs (all ended)
- blx04 job 457 = value 0 (label dl0), 4 clips, ended 09:35 PST; blx04 job 461 = value 1 (dl1), 4 clips, ended 09:37 PST;
  blx04 job 467 = value 1 again in a new process, 2 more clips, ended 10:20 PST. Three jobs, the limit. No failed job.
- post1243.sh made the exports, rows, pairs and TABLE-DL.txt (post1243.log, rc 0, about 10:29 PST).

## Result (rows: /home/smarton/fasth3/private/erosmax-dynlen/TABLE-DL.txt; reading: VERDICT-DL.txt, copy here)
- Same start noise in both arms at both counts (video 3cf73970d8b8d41b); repeats have identical frames; the value-0 clips
  equal task #1230's.
- Sign text (first.py): 6 forwards 0.46 (value 0) against 0.73 (value 1), ratio 1.59; 4 forwards 0.46 against 0.64,
  ratio 1.39. Leaves 0.29/0.36 and 0.34/0.36. Luma and detail of frames 0-24 equal.
- Looks (read by a model, nobody watched the motion): same text in both arms, outlines change in both; value 1 stronger
  and the sign slides slowly to the right.
- By RULE-DL.txt as written: not "behind it" at either count; the label is "undecided" at both, because the "not behind
  it" clause "same kind and strength of change in both arms" is not met (value 1 is worse). The rule was not changed.
- Cost on these jobs: +0.03-0.04 s a forward at value 1; 6-forward clip 12.94 against 13.16 s. No trace captured in
  either arm, so the trace cost is from the code only.
- The 0.90 (job 155, first.py, older tree and switch list) against 0.37-0.41 (task #1230's method.py rows; first.py reads
  the same clips 0.44-0.46): squared in VERDICT-DL.txt.

## Clean-up done
- Lossless frames deleted; the data folder /home/smarton/fasth3/data/t1243 removed and ledger entry #7195 closed. The
  jobs' logs and per-clip records were copied to /home/smarton/fasth3/private/erosmax-dynlen/logs/ first.
- The output folder stays (ledger entry #7196, until 12-17).
- One note to sulphur sent 10:43 PST (b74a46f8f5dfbd16; text in note-sulphur.txt): data only, no serving change proposed.

## For the hand-off's X line
- Serving's frame-0 pin and tone hold (host side) were not applied; nobody watched the motion (stills and strips read by a model).
- The driver holds no audio trace, so what a flip to 1 costs serving in warm traces (its audio decode trace is dropped under
  dynamic length: pipeline_minimax_h3.py:1085-1096) comes from the code, not from these jobs.
- The serving boxes' own environment was not read (no ssh there); the value 0 is from ltx-server's release code.

## Coordinator update 08:54 PST (acked)
- Context from task #1200: on Sulphur 3 + HyperFlow 8 the banner is lost with the switch at 0 alone and also with the matmul
  group at hifi4 alone, so that scene may tip on any small numeric change. Read our pair by RULE-DL.txt as written; no arm,
  no clip beyond the spec.
- In the S or X line: is the sign-text gap between the two values larger than the spread between the existing as-served
  clips of the same request measured in step 2? 6 forwards: task #1230's 0.46 and job 155's 0.90 (older switch list:
  3 of 6 forwards sparse, the four speed defaults on); 4 forwards: only one clip (0.46), say so.
