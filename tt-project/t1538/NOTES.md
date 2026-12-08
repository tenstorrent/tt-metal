# Task 1538 notes (ErosMax stream first + last: text that names the end picture's shot; card's 8 + 3 as reference)

## Done (2026-12-08, EST)
- 16:10 RULE.txt (five lines, how they are applied, arm T's texts), committed 8e5bfbd0e554 before any clip. Never rewritten.
- in/: mid.jpg, last.jpg, prompt.txt (as served), prompt-T-clip4.txt, prompt-T-clip5.txt (make_prompts.py wrote them).
- Tree: own worktree tt-project/worktrees/t1538-tree at ltx-rt 48f9f6a47a13 (model code as task 1534's head), build key
  1544d8031e07 (task 1140's build tree). Data: /home/smarton/fasth3/data/t1538. Ledger entry #8270 on blx04 (ends 12-15).
- Drivers: run1538.sh (job script; copies drive_t1538.py into the worktree so the tree's conftest gives the fixtures),
  drive_t1538.py (arms S, T, R; order T, R, S; each arm a block with one dropped warm-up clip), chain1538.sh (at most 2
  submits, TIMEOUT 600, preemptable through blx04-submit.sh), after-chain.sh (measure + pictures, CPU through fasth3-cpu),
  measure1534.py (task 1534's script, unchanged), extras1538.py (pairs, 2x crops, difference strips).
- Checks: bash -n, killscan clean, `run1538.sh v1tl check` ok, CPU-only collect finds test_t1538, device-lint rc 0,
  fasth3-box-health blx04 ok.

## Arms
- S as served: 3 small + 1 full, Euler, learned upscale, prompt.txt. Fallback when it does not fit: job 213's S clips
  (/home/smarton/fasth3/data/t1534/out/v1tl/), after-chain.sh copies them and writes the marker S-from-job213.
- T: as S, the shot lines of the text rewritten (per clip file).
- R: 8 small + 3 full (MINIMAX_H3_LOWRES_STEPS=8, MINIMAX_H3_REFINE_STEPS=3), sampler stays Euler so the step count is the
  one difference from S (the served start-picture 8 + 3 uses LCM; say so in the report).

## Next step
1. Launch: `ttp detach chain1538 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1538/chain1538.sh v1tl T,R,S`
   (see "Job" below once launched). Wait on tt-project/t1538/chain1538.done.
2. `bash tt-project/t1538/after-chain.sh v1tl`, then read /home/smarton/fasth3/data/t1538/out/v1tl/{rows.json,
   extras.json, sheet-*.png, strips-*.png, crops/*-f239-242.png, crops/*-f235-238.png}; line 2 by eye, ghost frames
   counted per arm and clip. `ttp note "FIRST: ..."` when the first arm is read.
3. Copy results to /home/smarton/fasth3/private/stream-endpicture/ (clips, rows, pairs, crops, strips, RULE.txt, texts,
   README). T passes on both clips: note to sulphur with the text rule and rows. T misses: proposal, no further arm.
4. Records-only read of recipe L's double picture (/home/smarton/fasth3/private/eros-adapters/round3/TABLE.txt) and the
   one test pair as a follow-up. Write result.json (message with verdict, background, gap, reconcile, conclusion).
5. At the end: remove the worktree and close ledger entry #8270, or leave it with its expiry and say so.

## Job
- 16:18 EST: chain launched detached (`ttp detach chain1538`, pid 4048916; log and rc in tt-project/state/runs/5821/,
  chain state chain1538.{state,log,results,done} beside this file). blx04 job 226 submitted 16:18 EST, queued behind
  job 224 (sulphur's serving window, up to 25 min) and job 225 (task 1526). Expected end about 16:50-17:00 EST.
- Wait on: `test -e tt-project/t1538/chain1538.done`. Then step 2 of "Next step". A failed job: quote the last 20 lines
  of /var/log/tt-device-broker/2026-12-08_211821_226.log and its first error line.
- extras1538.py was tested on job 213's S clips (pairs, crops, strips written; ffmpeg 4.4 needs `-vsync 0`).
  Baseline read: S clip 4 of job 213, frames 239-242 are all a see-through blend (4 ghost frames).

## Recipe L's double picture (records only, task 1523 round 3, /home/smarton/fasth3/private/eros-adapters/round3/TABLE.txt)
- Scene ex2fl (beach-bar pan, first + last picture, MINIMAX_H3_PROMPT_KEYFRAMES=1): L (v1n + LightX2V, 4 Euler
  forwards) at seed 42 shows a double picture at frames 24-130, strongest 45-90; clean at seeds 44 and 43; S from the
  same noise and the same text is clean at all three seeds.
- The text begins "The camera frames a steady medium shot of the young, athletic man" (tt-project/t1523/FACTS-pan.md
  1.7) while the two pictures are a pan apart: the text contradicts the end picture there too.
- L's camera moves least where it ghosts: 0.141 px a frame at seed 42 (S 0.848), 0.464 at seed 44, 0.723 at seed 43.
  So the same cause is possible: L follows the text's "steady" shot and bridges the two pictures with a dissolve, S
  moves the camera. Against it: the same text is clean on two of three seeds, and the ghost sits mid-clip, not at the
  pinned end.
- The one pair that tests it: L, ex2fl, seed 42, same noise, the text as rendered against a text that names the pan
  (camera pans from the first picture's view to the last picture's view); rows: ghost window by eye, camera px a frame.

## Post step (16:24 EST)
- `ttp detach post1538` (pid 73738) runs post1538.sh: it waits for chain1538.done, then runs after-chain.sh v1tl.
  Log and rc: tt-project/state/runs/5821/post1538.{log,rc}. Wait on:
  `tt-project/harness/bin/ttp detach --check tt-project/state/runs/5821/post1538.rc`.
- At the wake: read chain1538.results and post1538.log; rc 0: go to the reads of step 2 (rows.json, extras.json,
  measure.log, sheets, strips, crops); else run after-chain.sh by hand after the fix. Commit chain1538.{state,log,
  results,done} with tp-commit once the chain has ended.
