# Task 2055: ErosMax fast 3 + 1 and 3 + 2 against 8 + 3 on the serve-line tree (speed-against-quality table)

Order: message id 7046 (21:59 PST 12-16). Obligation o1126. no_push: measurement, drivers, clips and notes only.
Pass lines: tt-project/t2055/PASS-LINES.md (committed before any clip; commit time in the State list).

## Fixed facts
- Tree: the serve line of /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt at my start (22:06 PST 12-16):
  0f426385c2fe2381ed95a535656dd03b070dac67 (moved 19:13 PST 12-16 by task 2029). Build key 91b739f8f40b
  (/home/smarton/fasth3/data/builds/91b739f8f40b on blx04; build-91b739f8f40b on the yyz2-c21u08 lane).
- Request: task 2040's (first + last pictures home.png, the long prompt, 10 s, 1344x768, seeds 42-44). The order says
  'the same start-picture case': task 2040's case is first + last pictures, and the fast keys send PROMPT_KEYFRAMES=1.
- Keys (K = MINIMAX_H3_; tt-project/t1971/SERVED-RECIPES.md, serving's h3.py read only):
  web default: K SAMPLER=lcm, LOWRES_SCALE=2/3, LOWRES_UPSCALE=learned, LOWRES_STEPS=8, REFINE_STEPS=3, PROMPT_KEYFRAMES=1
  fast 3 + 1:  K SAMPLER=euler, LOWRES_SCALE=2/3, LOWRES_UPSCALE=learned, LOWRES_STEPS=3, REFINE_STEPS=1, PROMPT_KEYFRAMES=1
  fast 3 + 2:  the fast keys with REFINE_STEPS=2.
- Kit: task 2040's driver and readers copied with names changed (2040 -> 2055); only the job list and the submit differ.

## State (append only)
- 22:11 PST 12-16: pass lines and look rule written and committed (72637aba0cbb, 22:11:14 PST); no clip exists, no job sent.

## State 22:18 PST 12-16 (kit copied, not yet edited or run)

- Kit in this folder: drive2055.py + readers (sed copies of task 2040's), run2055.sh / chain2055.sh / env2055.yaml
  (sed copies of task 1998's blx04 files), fasth3_ab.py, blx04-submit.sh (template + reason and due lines).
- Arms of the one same-noise job (j1): srv = 8 + 3 LCM (recipe l83), fast31 = 3 + 1 Euler (e31), fast32 = 3 + 2 Euler
  (e32, to add). Request keys only; tree defaults pick the rest (device LCM step key left unset, no rows added to
  REFINE_SOUND_ON by the driver: "as the tree runs it by default").
- Tree defaults on 0f426385c2fe (models/.../policy.py) for 10 s 1344x768 first + last:
  8 + 3 LCM: device LCM step on (LCM_DEVICE_STEP_ON), refine pass's sound (REFINE_SOUND_ON), no colour const.
  3 + 1 Euler: refine pass's sound, colour const on (REFINE_COLOR_CONST), pictures in the prompt (PROMPT_KEYFRAMES=1 sent).
  3 + 2 Euler: in no table: first pass's sound, no colour const. Named difference beside 3 + 1; follow-up: 3 + 2 with
  a REFINE_SOUND_ON row and MINIMAX_H3_REFINE_COLOR=const.
- 10-at-once driver: task 2021's drive2021.py (imports the single-clip driver, overrides _side/_clip/_run_cell).
- Next: edit drive2055.py (e32, JOBS j1, sound hook record-only), run2055.sh (W default
  /home/smarton/fasth3/data/t2055/tree-0f426385c2fe); make /home/smarton/fasth3/data/t2055/{job,cwd,tmp,out} and the
  tree snapshot (git archive 0f426385c2fe conftest.py models pytest.ini tests tt_py_test_utils_common; COMMIT);
  `python drive2055.py plan j1`; `bash run2055.sh 570 j1-1 check`; ledger entry; scale note; chain detached.

## State 22:27 PST 12-16 (run 8317, after the 4th compaction)

Done:
- Kit edited: drive2055.py (recipe e32 = Euler 3 + 2; job j1 = srv, fast31a, fast32a, fast32r on seeds 42-44, 17 clips,
  about 388 s of 570 s; job j2 = web83x10, fast31x10, fast32x10, 10 requests each, about 498 s; no REFINE_SOUND_ON row
  added, device-step key left unset; fast32r alone gets the refine pass's sound in-process and REFINE_COLOR=const),
  b10_2055.py (task 2021's batch runner on drive2055), run2055.sh (tree default = the serve line's snapshot, j2 picks
  b10_2055.py), chain2055.sh (the spec's blx04 reason).
- Data folder /home/smarton/fasth3/data/t2055 {job,cwd,tmp,out,tree-0f426385c2fe}; ledger entry 11354 (undo rm -rf).
- Collect-only checks pass: `run2055.sh 570 j1-1 check`, `run2055.sh 570 j2-1 check`.
Next:
1. `ttp note "scale: ..."`, then
   `ttp detach t2055-c1 --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t2055/job/chain2055.sh c1 j1:2:0045 j2:3:0045`
   done marker /home/smarton/fasth3/data/t2055/c1.done; rows in /home/smarton/fasth3/data/t2055/out/*/rows.jsonl.
2. After j1: `ttp note "FIRST: ..."` (single-clip seconds and stage split), box-hours, reads (judge2055.py, pic2055.py,
   flk, background tool, fasth3-score --device --list, pairs under /home/smarton/fasth3/private/fast-recipes-table/,
   words by t2047/read2047.py), `ttp note "ROWS ..."` per recipe.
3. After j2: batch rows (t2021/read2021.py), TABLE.md, obligation o1126 receipt, result.json.
