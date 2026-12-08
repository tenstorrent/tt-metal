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
(not launched yet)
