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

## State 22:25 PST 12-16 (run 8317, after the 4th compaction)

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

## State 22:32 PST 12-16 (run 8317, before the hand-off `waiting`)

Launched, both detached from run 8317 (they outlive the run):
- `t2055-c1` (about 22:26 PST): `chain2055.sh c1 j1:...` then, only if it exits 0, `chain2055.sh c2 j2:...`.
  Markers `$Q/c1.done`, `$Q/c2.done` hold the exit code (Q=/home/smarton/fasth3/data/t2055).
  Logs `$Q/chain.log`, `$Q/chain-steps.log` (job id and exit per try), state `$Q/c1.state`.
  At 22:31 PST still "submit refused (try 10)": blx04's broker runs task 2049's job 310 and two
  jobs of the serving project wait (311, 312); other owners go first. No job of mine accepted, no clip yet.
- `t2055-seq` (about 22:29 PST): `seq2055.sh` waits for `c1.done`, runs `secs2055.py` and `gate2055.py`
  on j1, then `after2055.sh j1 fast31a fast32a fast32r` (remote parts at once, local parts after `c2.done`),
  marker `$Q/seq.done` (0 ok, 2 a judge failed, 4 no c1 in 4 h, 5 c1 failed, 6 gate missed), log `$Q/seq.log`,
  `$Q/after-j1.log`.

Where results land:
- j1: `$Q/out/j1/{rows.jsonl,clips.jsonl,clip-<arm>-s<seed>.mp4,audio-...}`; seconds `$Q/read/secs-j1.txt`.
- reads: `$Q/read/<arm>/{pairs-srv-<arm>.tsv,rows-<arm>.jsonl,flk-<arm>.jsonl,bgstab-<arm>.jsonl,judge-<arm>.txt}`,
  VBench logs `$Q/score/j1-<arm>-s<seed>.log`, route `$Q/read/vbench-route-j1.txt`,
  sheets and pairs `/home/smarton/fasth3/private/fast-recipes-table/t2055-<arm>`.
- j2: `$Q/out/j2/rows.jsonl` (rows with "row": "batch"); reader `tt-project/t2021/read2021.py`.

Next steps, in order:
1. On `c1.done` = 0: `ttp note "FIRST: ..."` within 10 minutes from `$Q/read/secs-j1.txt` (single-clip
   seconds and stage split of srv, fast31a, fast32a, fast32r; tree 0f426385c2fe, box blx04, job id, AICLK, load);
   `fasth3-box-hours add blx04 2055 <seconds> <what>`; `ttp obligation progress o1126 ...`.
2. On `seq.done`: judge files, the look on the pairs (seed, frame, crop file), words by
   `t2047/read2047.py` on yyz2-c31u02 (or say the line is not judged), `ttp note "ROWS ..."` per recipe.
3. On `c2.done`: batch rows (dev_per_clip_s, ready_per_clip_s), AICLK and 1-minute load; box hours.
4. TABLE.md (first line on luma), per-seed table in the pairs folder, tp-commit, obligation receipt,
   result.json with `cells`, `message` (the table), `no_push`.
Fallback named by the spec: blx04 held more than 15 minutes (from about 22:26 PST, so 22:45 PST on) and
yyz2-c21u08's broker not held with its full mesh: send the jobs there through the broker kit
(templates/broker-box/send.sh, BROKER_BOX_QUIET=1, device-lint first, -t 600). At 22:11 PST that box was
held by its health gate, so not usable then.

## State 22:58 PST 12-16 (run 8327, after the reads)

Done: job j1 (blx04 broker job 313, 22:36:59-22:42:29 PST, tree 0f426385c2fe, AICLK 1350, 12 clips, gate ok) and
job j2 (blx04 broker job 315, 22:44:32-22:51:45 PST, AICLK 1350, 3 batch rows). `c1.done`, `c2.done`, `seq.done`,
`words.done` all 0. Box hours booked (330 s, 433 s). FIRST note and the 10-at-once note are posted.

Results in hand (Q = /home/smarton/fasth3/data/t2055):
- 10 at once, seconds a clip to end of device work / to finished video (load1): 8 + 3 14.03 / 14.10 (120.5);
  fast 3 + 1 6.73 / 6.80 (63.3); 3 + 2 8.66 / 8.73 (67.9). Single clip wall: 13.66, 6.48, 8.34 (fast32r 8.29).
  Stage split: `$Q/read/secs-j1.txt`; batch rows: `python_env/bin/python tt-project/t2021/read2021.py $Q/out/j2`.
- Words: every arm 10 of 10 on seeds 42-44, nothing outside the line (`$Q/read/words-j1.jsonl`).
- Judge files `$Q/read/<arm>/judge-<arm>.txt` (device-backend VBench): all three arms COUNT MISSED.
  Every arm: detail and hair against the start picture on all seeds, loudness over 1 LU, still-quarter flicker
  on seed 44. fast31a: background ratio 1.286 on seed 44, last-frame PSNR -0.76 dB on seed 43, luma f8/f24.
  fast32a and fast32r: VBench background_consistency 0.9711 / 0.9708 under bar 0.9741. Sound floor (from
  `table-<arm>.md`, bar = 8 + 3's seed SD 1.96 dB, never 3 dB): fast31a +0.06 / +2.00 / +4.77, fast32a
  +0.32 / +1.55 / +3.05, fast32r +0.58 / +3.01 / +7.06 dB.
- Near lines waiting on a CPU rescore: motion_smoothness (all arms), background_consistency (fast31a).

Next steps, in order:
1. CPU rescore: list `$Q/score/list-cpu.txt` (12 clips, `background_consistency,motion_smoothness`, logs
   `$Q/score/cpu-j1-<arm>-s<seed>.log`), detached as `t2055-cpuvb`; then
   `judge2055.py <arm> --vb-left '.../cpu-j1-srv-s%s.log' --vb-right '.../cpu-j1-<arm>-s%s.log'` (check its options).
2. The look on the stills and 2x crops in `/home/smarton/fasth3/private/fast-recipes-table/t2055-<arm>/`
   (a subagent), per-seed table in that folder.
3. `ttp note "ROWS ..."` per recipe, TABLE.md, tp-commit, `ttp obligation receipt o1126`, result.json
   (`cells`, `message` = the table, `no_push`).

## State 23:07 PST 12-16 (run 8327, after the 4th compaction)

Done since 22:58: the look (model subagents on stills, 2x crops and motion sheets; `$Q/read/look-j1.md`, copy `P/LOOK.md`;
sheets by `look2055.sh` in `P/sheets/`), ledger #11386 for the pairs folder P, `misses2055.py` (the missed lines of an arm
as a markdown table, copied from the judge file; `--cpu` takes `judge-<arm>-cpu.txt` where it exists).

Running: detached `t2055-cpuvb` (CPU rescore of the 12 clips, background_consistency and motion_smoothness, on
yyz2-d26u08 since about 22:59 PST; rc file `tt-project/state/runs/8327/t2055-cpuvb.rc`, logs `$Q/score/cpu-j1-<arm>-s<seed>.log`,
symlinks `cpu-<arm>-s<seed>.log`). At 23:06 PST: no log has its VB line yet.

Verdict in hand (device-backend VBench): none of fast 3 + 1, 3 + 2 (as the tree runs it) and 3 + 2 with colour step and
refine sound holds every written line; only 3 + 1 is under 8.0 s (6.73 s a clip, 10 at once); 3 + 2 is 8.66 s.

Next, in order:
1. `ttp note "ROWS ..."` for fast 3 + 1 and 3 + 2.
2. TABLE.md: header and seconds by hand from `read/secs-j1.txt` and `read2021.py $Q/out/j2`; the missed lines by
   `python_env/bin/python tt-project/t2055/misses2055.py fast31a="fast 3 + 1" fast32a="3 + 2" fast32r="3 + 2 + colour step + refine sound"`;
   sound floor from `read/<arm>/table-<arm>.md`; the look from `read/look-j1.md`; the card from t2053/WEB-DEFAULT-BEYOND.md 79-90.
3. When the rescore's rc is 0: `judge2055.py <arm> --vb-left "$Q/score/cpu-j1-srv-s%s.log" --vb-right "$Q/score/cpu-j1-<arm>-s%s.log"
   > $Q/read/<arm>/judge-<arm>-cpu.txt`, the two near lines into TABLE.md, `index2055.py` for the per-seed tables in P.
   Not done by the time the table is written: hand off `waiting` on the rc file with the table already in `message`.
4. tp-commit, `ttp obligation receipt o1126`, result.json (`cells`, `message` = the table, `no_push`).

## State 23:14 PST 12-16 (run 8327, after the 5th compaction)

Done: TABLE.md written from records by `mktable2055.sh` and committed (230857d40b3b, device-backend VBench);
`index2055.py` adapted to this task's arms (fast31a, fast32a, fast32r; folders `t2055-<arm>` in the pairs
folder) and run: P/INDEX.txt, P/t2055-<arm>/INDEX.txt and table-<arm>.md exist; TABLE.md copied to P.
Verdict on record: none of the three recipes holds every written line; fast 3 + 1 is the only one under 8.0 s.

Open: the CPU rescore `t2055-cpuvb` (yyz2-d26u08; 20 of 24 parts done at 23:14 PST; rc file
`tt-project/state/runs/8327/t2055-cpuvb.rc`). Near lines it settles: background_consistency on fast 3 + 1,
motion_smoothness on all three arms.

Next, in this order:
1. rc 0: for each arm `python_env/bin/python tt-project/t2055/judge2055.py <arm> --vb-left
   "$Q/score/cpu-j1-srv-s%s.log" --vb-right "$Q/score/cpu-j1-<arm>-s%s.log" --data $Q` with stdout to
   `$Q/read/<arm>/judge-<arm>-cpu.txt`; write `$Q/read/vb-cpu.md` ("## VBench on CPU", device against CPU per
   arm); `tt-project/t2055/mktable2055.sh --cpu`; fix the hand-written top-table cells in mktable2055.sh if a
   near line turns into a miss; `index2055.py --data $Q --pairs $P`; copy TABLE.md to P.
2. tp-commit, `tp-commit --check`, `ttp obligation receipt o1126`, result.json (`cells`, `message` = the
   table, `no_push`).
Rescore not done when the rest is ready: hand off `waiting` on the rc file, the table already in `message`.

## State 23:19 PST 12-16 (run 8327, after the 6th compaction)

- New scripts, all in this folder: `cpuvb2055.py` (the "VBench on CPU" section from the device and CPU judge files),
  `finish2055.sh` (one command for everything after the rescore: CPU judge files, `read/vb-cpu.md`,
  `mktable2055.sh --cpu`, the index, the copy of TABLE.md to the pairs folder), `handoff2055.py RUN_DIR --cpu-line
  "<what the rescore said>" [--waiting]` (writes result.json; `message` is TABLE.md's text).
  `misses2055.py --cpu` takes only the NEAR VBench lines from the CPU judge file.
- CPU rescore `t2055-cpuvb`: ended rc 0 at 23:20 PST (12 scored, 0 failed, 1332 s on yyz2-d26u08); the rc file is `tt-project/state/runs/8327/t2055-cpuvb.rc`.
- Next: rc 0 -> `tt-project/t2055/finish2055.sh` from the project root; read its VB lines; a near line that misses on
  CPU goes into that recipe's hand-written cell in `mktable2055.sh` (rerun with `--cpu`, copy to the pairs folder);
  tp-commit; `tp-commit --check`; `ttp obligation receipt o1126`; `handoff2055.py`.

## State 23:21 PST 12-16 (run 8327): table final

- `finish2055.sh` ran: the near VBench lines pass on CPU too (background_consistency on fast 3 + 1 by 0.00198;
  motion_smoothness: fast 3 + 1 by 0.00021, 3 + 2 by 0.00001, the extra arm by 0.00009); background_consistency on
  3 + 2 and on the extra arm misses on both backends (CPU 0.9711 and 0.9714 against a bar of 0.9741). The verdict is
  unchanged: no recipe holds every written line. TABLE.md (271 lines) is final, a copy is in the pairs folder.
- Left: tp-commit, `tp-commit --check`, the obligation receipt, `handoff2055.py $TTP_RUN_DIR --cpu-line "..."`.
- 23:26 PST: a read-through of TABLE.md found 10 wording slips (the "misses the most" sentence, a look finding on fast
  3 + 1 seed 44 not in its cell, one miss without its size, three bare task numbers); all fixed in `mktable2055.sh`,
  `misses2055.py` and `read/look-j1.md` (copied to the pairs folder as LOOK.md), table rebuilt (274 lines).
