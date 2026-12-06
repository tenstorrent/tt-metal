# Task 1369: head-dip hold in the full-size forwards only (arm A), device rows

State 2026-12-05 17:00 PST: CLOSED with a closing answer. Arm A does not remove the head dip; nothing landed.

## Result
- Answer for order o497 (a proposal to the user): /home/smarton/fasth3/private/head-dip-rate/hold-A/ANSWER-o497.txt
- 5-seed rows (blx04 jobs 069 Euler, 070 LCM; tree 9c0abb1b68b5; seeds 42 43 49 44 50; same noise 5 of 5):
  hold-A/rows-lcm.txt, rows-euler.txt. R1 fails on both blocks (LCM: A 0 13 0 10 1 | served 0 13 0 13 1; Euler: A 18 6
  14 0 0 | served 18 7 14 0 0); R7 holds (largest rise +0.002). Arm A is closed by the rule.
- Arm H's two-pass clips of task 1356 by R7: hold-A/rows-H-R7.txt (`harness/bin/fasth3-cpu python_env/bin/python -I
  tt-project/t1369/r7h.py /home/smarton/fasth3/private/head-dip-rate/input/clips-2p`): fails (f239 0.854 against 0.688).
- Arms B and C sized, not built: RULE-HOLD-ADD-1369.txt A7 (B about 40 lines + tests, C 60-100 lines).
- Pairs at 1280 px: /home/smarton/fasth3/private/head-dip-rate/pairs-A/1280/ (pairs1280.sh; 10 of A, 2 of H). The
  1920 px pairs, head windows, difference clips and opening sheets are one folder up.
- Coordinator update of 16:34 PST: no 10-seed job for A, nothing of A to ltx-rt, the local branch stays as it is
  (head 9c0abb1b68b5, not pushed).
- The dynamic_degree scoring (score1369e / score1369l) was stopped at 16:55 PST with `ttp detach --stop`; no score was
  read (RULE-HOLD asks VBench only at the 10-seed stage): RULE-HOLD-ADD-1369.txt A8. No vb-<block>-dynamic_degree.txt exists.

## If the work is picked up again
- Nothing runs. The user decides between: a CPU-only run of the card's ComfyUI small pass on the seeds that duck (copies
  under /home/smarton/fasth3/data/t1094/dl-comfy and /home/smarton/fasth3/data/t1030/card), arm B, or leaving the dip.
- The 10-seed driver is still here (`both1369.sh ten`); it is for an arm that holds R1 and R7 on 5 seeds. None does.

## Earlier state (15:19 PST), kept for the record
## Done
- Branch `ttp/t1369-continue-head-dip-hold-that-keeps-motion`, head 9c0abb1b68b5 = ltx-rt 5a0f0eada81f + c483a076c3e5
  (the `full` value of MINIMAX_H3_FIRST_LATENT_HOLD, cherry-pick of 08197d982817) + 9c0abb1b68b5 (the four clean-ups).
  265 CPU tests pass (`bash tt-project/t1327/cputest.sh <worktree> <the two test files>`).
- Rule addition written before any clip: /home/smarton/fasth3/private/head-dip-rate/RULE-HOLD-ADD-1369.txt (A1-A6).
  Serving sends LCM (ltx-server ebb85731, ltx_server/h3.py TWO_PASS_ENV) and no hold key, so the verdict is read on
  the LCM block (2l against 2p); the Euler block (2a against 2e) is the rule as written and is given in full.
- Data staged: /home/smarton/fasth3/data/t1369 (ledger #7449; reuse of data/t1327 is ledger #7452).
- 5-seed jobs submitted 14:57 PST: blx04 job 069 (Euler: 2e then 2a, seeds 42 43 49 44 50) and job 070 (LCM: 2p then
  2l). Driver: `ttp detach chain1369` running both1369.sh (chains a and b; state in a.state / b.state here).

## How results arrive
- After each job chain1369.sh runs post1369.sh v1t: measure1369.py post (raw export, head rows into
  /home/smarton/fasth3/private/head-dip-rate/hold-A/rows), rows1369.py euler|lcm (R1-R7, the noise check, bgkept, chest
  fur, the seconds split, into hold-A/rows-<block>.txt and .json; first-<block>.txt once both arms have the five seeds,
  sent as the FIRST note; marker first-note.<block>.sent here), then pairs1369.sh <block> (pairs, 2x slow head window,
  difference clip and opening sheet per seed under /home/smarton/fasth3/private/head-dip-rate/pairs-A/).
  The chain's rc file appears only after these post steps.
- dynamic_degree: `ttp detach score1369e` / `score1369l` run score1369.sh <block> dynamic_degree: each waits for
  first-<block>.txt, then scores both arms' raw exports through harness/bin/fasth3-score --list and writes
  hold-A/vb-<block>-dynamic_degree.txt (rc files score1369e.rc / score1369l.rc in run folder 4937).
- rows1369.py and pairs1369.sh were dry-tested on task 1356's 2h against 2e clips (seeds 42, 44):
  /home/smarton/fasth3/data/t1369/tmp/rowstest/ (the seconds split reconciles there: 13.36 of 13.36 s).
- By hand: `harness/bin/fasth3-cpu bash tt-project/t1369/post1369.sh v1t`.

## Next step
1. Read hold-A/rows-lcm.txt, rows-euler.txt and vb-<block>-dynamic_degree.txt; look at the pairs (an AI look). End condition (coordinator, 12:45 PST): A still ducks by R1 or loses
   motion by R7 on 5 seeds -> no 10-seed job; pairs under /home/smarton/fasth3/private/head-dip-rate/pairs-A/ and the
   closing answer.
2. R1 and R7 hold on the LCM block: `T1369_CAP=8 ttp detach chain1369ten --idle-ok "waits on the blx04 broker" -- bash
   tt-project/t1369/both1369.sh ten`, then rows on 10 seeds, VBench (`score1369.sh <block> - 42 43 44 45 46 47 48 49 50 51`), default
   for the one cell, landing.
3. Reply once to sulphur's note fc39e85e0e4c5a23 with the rows; `ttp obligation receipt o497` when the answer exists.
