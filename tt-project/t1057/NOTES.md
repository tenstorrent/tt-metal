# t1057 refine switch: state and next step (times PST, 2026-11-30)

Landed: `MINIMAX_H3_REFINE_STEPS` is on ltx-rt since 07:30 as 8f79ff9811f4 (268 added lines, checks 4 passed, review pass; the
5x rerun of the 7 added tests was skipped by checks: say so in the hand-off). The coordinator posted the landing and sent
sulphur a note: send no second landing note. No code change is open. Follow-up kept from the review: a host test of the hook in
`_denoise_and_decode`.

Rule: `RULES.txt` (written 06:38 before any clip; never rewritten). Result folder:
`/home/smarton/fasth3/private/dense-parity-v1t/refine-switch/`. Data: `/home/smarton/fasth3/data/t1057/`.

## Final state (run 3835, 11:40 PST 11-30): done

Nothing is left. Job 647 completed (exit 0, 12 clips, 08:44); `post1057d` ended rc 0 at 11:02 with every stage and VBench (12
clips scored on blx04's places). In run 3835: AI look on the 8 dense still sheets -> `looks.json`; `gap.txt` rewritten dense
first; `page` run again (REFINE-SWITCH.txt, 220 lines); rank line removed (harness 4dfa3ce6); scratch deleted
(`data/t1057/tmp`, `tree-8f79ff9811f4`, `dit_cache`; clips and VBench logs kept); o278 receipt filed; the chat message is
`message` in run 3835's result.json.

Dense set (all dense, export /v1 x264 ultrafast crf 20 no sharpen), spike height ctl / 8+3 / 6+3 / Chili: c4-s42 0.0417 /
0.0360 / 0.0356 / 0.0300; c4-s43 0.0492 / 0.0313 / 0.0300 / 0.0263; c1-s42 0.0267 / 0.0167 / 0.0178 / 0.0179; c1-s43 0.0241 /
0.0177 / 0.0173 / 0.0136. Arm rule: 4 of 4 pass for both arms; at or below Chili on both measures: 1 of 4 each (c1-s42).
Render: control 16.51 s, 8+3 23.47 s, 6+3 19.41 s (gap to 3.7 s: 12.81, 19.77, 15.71 s); the switch alone about 5.84 s.
Background: no pair counts under bgstab's camera rule (0.35-0.46 px a frame, it needs 0.5): no verdict by the tool, none
outside. Sound: full-scale share is on the track's own channels and rate, 0.0 everywhere.

Open: the user's look at the pairs and his word on the seconds a clip. No default changed. `post1057.py`: `T1057_SET`
(default dense) picks the set for the stages; `page` always writes both sets, dense first.

## Attention modes of every clip (note sent 08:17)

Tree default, nothing set, 10 s text, both files: Sol-Attn preset 10eros-max; 8 forwards = 3 dense + 5 Sol, 6 = 3 + 3.
- Job 632 (v1 Turbo): plain = tree default (Sol), 13.60 s; 8+3 LCM = H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0, all 11
  forwards dense, 22.91 s.
- Job 634 (Mystic): control Sol (median 13.81 s); 8+3 and 6+3 LCM = Sol main pass + 3 dense refine forwards (20.32 s,
  17.55 s); 4 reference clips all dense via H3_SOL_DENSE_JOB=1 (16.35 s). Split: 8+3 = control + 6.51 s (refine forwards
  5.54, refine set-up 0.25, LCM main pass +0.79, about -0.07).
- Job 647 (Mystic): all 12 clips all dense. Step cache unset everywhere.

## Cell v1t-8p3-lcm-match: cause and control (done 08:30; `cell2.txt` in the result folder, shown by `page`)

Miss by the rule (36.26 dB against bar 38.99; worst tenth +3.0% against bar 2%); the rule stays, the miss is reported.
- Cause: no defect. Same attention (all dense), sigmas, noise hashes, refine seed 1042, LCM generator seed 1043; the LCM main
  pass alone is frame-identical between 1048's landed step and 1045's host edit. The re-noise differs by rounding: the
  switch's `scale_noise` uses t = 1 - 0.813 in float32 (rows weight 0.1869999766), 1045 used Python floats (0.1870000064).
  `renoise1057.py` (host): with 1045's saved rows and the same noise (hash edc20f665521b218) 1045's formula gives its
  recorded start ce7e89fb9c7ec50a, the switch's gives 69e9f26c6b33cf48; 48.8% of values differ in the last bit (largest
  2.4e-07). Growth over the 3 forwards (to about 39.6 dB before the encode) was not measured on its own.
- Cut against no refine, same export, all dense (`cell2ctl1057.py`, `cell2-controls.json`): against 1045's dense Euler
  8-forward clip spike height 0.0355 -> 0.0325 (-8.5%), worst tenth 0.039 -> 0.034 (-12.8%); against its dense LCM
  8-forward clip 0.0410 -> 0.0325 (-20.7%), 0.043 -> 0.034 (-20.9%). Holds, 1.5 to 2.6 points smaller than 1045's clip.

## First (Sol) set, on file since 07:51 (export /v1, x264 ultrafast crf 20, no sharpen)

Spike height ctl / dense ref / 8+3 / 6+3 / Chili: c4-s42 0.0534 / 0.0417 / 0.0343 / 0.0351 / 0.0300; c4-s43 0.0601 /
0.0492 / 0.0302 / 0.0319 / 0.0263; c1-s42 0.0357 / 0.0267 / 0.0170 / 0.0183 / 0.0179; c1-s43 0.0321 / 0.0241 / 0.0170 /
0.0170 / 0.0136. All four cells pass the arm rule against the Sol control; 8+3 reaches Chili on both measures in 1 of 4
cells, 6+3 in 0 of 4. Background: all inside.

Ledger entries 6748 (data folder) and 6749 (result folder) stay open.
