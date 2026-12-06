# Task 1402 state (short; updated 02:20 PST 12-06)

- Rule: /home/smarton/fasth3/private/blur-textonly/mystic-fullfile/scene2/RULE-SCENE2.txt, sha256 c5ef3242...c691
  (01:53 PST, before any clip; read-only; later thoughts are dated additions below its last line).
- Scenes: A = ex6 (woman and yak, camera orbit, case of task 1351), B = ex1 (owl in the shop, still camera, case of
  task 1385). 10 s, 1344x768, seeds 42 43 44. Windows, MARGIN and lines: in the rule.
- Both arms render on ltx-rt 4357e651603e (data copy /home/smarton/fasth3/data/t1402/tree-4357e651603e):
  mys = served Mystic v1tm025 (comfy_pruned), 8 small + 3 full LCM, MINIMAX_H3_PROMPT_KEYFRAMES=0 (arm "text");
  lxf = folder v1nm025 + LightX2V v1.3 at 1.0 (cached leaf ..._97b775707bb5_x1.0, read-only cache hit), 4 small + 3 full
  LCM, MINIMAX_H3_PROMPT_KEYFRAMES=1 (arm "r4tree", the recipe); optional third arm "r4text" (key 0).
- Staged on CPU by prep1402.sh (ran 02:05 PST). run1402.sh <label> check and the collect check pass for both labels.
- Chains (ttp detach, run 5043): chain1402mys (label mys, 6 clips), chain1402lxf (label lxf, 6 clips + 6 optional).
  Files tt-project/t1402/<name>.{state,log,results,ran,done}; clips /home/smarton/fasth3/data/t1402/out/<label>/
  <label>-<case>-10-<arm>-s<seed>.{json,yuv}.
- Results folder R=/home/smarton/fasth3/private/blur-textonly/mystic-fullfile/scene2 (pairs under R/pairs).
- Ledger: blx04 change #7541 (data folder and results folder).

## Left to do
See NOTES.md (exact next step).
