# Task 1317: head dip of the 8+3 recipe on ErosMax (small pass against refine)

Order: user message id 3135 ("Ask 3020 (head-dip job): yes, run it and go on from its answer to a fix."), obligation o498.
No push: a search job with request keys only. Times below are PST (2026-12-05).

## Rule
`/home/smarton/fasth3/private/head-dip/RULE-DIP.txt`, sha256 fdf0dcdb1d1c890f226534905820832a9a662ab198e779b87449daff46f22d92
(copy and hash in this folder). Written before any clip existed and never rewritten.
- Its header says "Written 02:58 PST"; the file was written at about 02:52 PST (its mtime). The text is unchanged.
- Arm U ("C with MINIMAX_H3_REFINE_STEPS=0") cannot be made with request keys: the tree refuses 8 small forwards with
  no refine (`_lowres_stage`). U is made as one more decode of the latent the upscaler hands to the refine, inside the
  same clip (the `2e` and `2p` arms write `<name>.u.yuv`). Same picture content as the rule's U; said in the hand-off.

## Arms (driver tokens; label v1t = ErosMax, hedgehog ex4 start picture, 10 s, 8 forwards)
| rule | token | what |
| --- | --- | --- |
| C | `ex4s-10-f8-2e-s42` | 8 small Euler + learned upscaler + 3 full; also writes U (`.u.yuv`) and the small pass's latent (`.small.npy`) |
| A, cell two-pass-euler-bicubic-s42 | `ex4s-10-f8-2b-s42` | C with MINIMAX_H3_LOWRES_UPSCALE=bicubic |
| B, cell small-pass-euler-s42 | `ex4s-10-f8-se-s42` | one pass of 8 Euler forwards at 896x512 from the small pass's inputs (`.rows.npy`) |
| seed 44 (optional, in this order) | `2b-s44`, `se-s44`, `sl-s44` (B with LCM), `2p-s44` (C with LCM = as served, with U), `2q-s44` (A with LCM) | |

B is the small pass of the two-pass clip by the code (same noise crop, same picture, same sampler and step grid, dense
attention); the job proves it per seed: `<name>.rows.npy` of B against `<name>.small.npy` of C (byte-equal or PCC >= 0.999).

## Files
- `drive_t1317.py` the driver (test `test_t1317`), `run1317.sh` the job script (tree f08d45a1ebf1 = our last ltx-rt
  landing, built libraries of worktree t1140-land), `prep1317.sh` the data folder (copies of task 1302's tree, weight
  links and kernel cache; start picture and prompt identical to task 1280's), `chain1317.sh` + `blx04-submit.sh` the
  one broker job (600 s, preemptable; cap 1 job per fix of the driver), `spec-<name>.txt` written by the chain.
- Data: `/home/smarton/fasth3/data/t1317` (machine change #7352), results `/home/smarton/fasth3/private/head-dip`
  (machine change #7353).
- Device order: the submit goes through `ttp lock blx04-device -- fasth3-blx04-locked-run` (the rank check; task 1317
  has priority 2, the stream cuts of task 1316 priority 1). No check of our own goes around it.

## State and next step
(this section is rewritten at each hand-off)

03:40 PST 12-05:
- Host checks done: `run1317.sh v1t check <plan> <optional>` ok, the collect mode (CPU only) collects `test_t1317`,
  `ttp killscan` clean on the four scripts, box health / occupancy / change list read.
- The one job: blx04 broker job 723, submitted 03:36 PST (the `LINE:` note is in), 600 s preemptable, by the chain
  `dip` (`chain1317.sh dip v1t <plan> <optional> 1`), detached as `chain1317` of run 4802
  (log `tt-project/state/runs/4802/chain1317.log`, rc `tt-project/state/runs/4802/chain1317.rc`; chain state
  `tt-project/t1317/dip.state`, `dip.log`, and at the end `dip.done` with the job's rc and `dip.results`).
  At the submit it stood second in the line, behind job 721 (task 1318, running) and job 722 (task 1316, stream cuts).
  The chain writes one `WAIT20:` note itself if the job still waits 20 minutes after the submit (`dip.wait20.723`).
- Plan (required, in order): `ex4s-10-f8-2e-s42` (C, with U), `ex4s-10-f8-2b-s42` (A), `ex4s-10-f8-se-s42` (B).
  Optional, as time allows: `ex4s-10-f8-2b-s44`, `ex4s-10-f8-se-s44`, `ex4s-10-f8-sl-s44`, `ex4s-10-f8-2p-s44`,
  `ex4s-10-f8-2q-s44`. Records in `/home/smarton/fasth3/data/t1317/out/v1t/` (`<name>.json`, `.error` on a failure).
- Next step once the chain ended (`ttp detach --check tt-project/state/runs/4802/chain1317.rc` exits 0):
  1. `cat tt-project/t1317/dip.done tt-project/t1317/dip.results`; a failed job: its last 20 log lines and first
     error line (`tt-device-mcp logs 723 | tail -n 20`) before any cause is named. The cap is one job per fix of
     the driver: a second job needs a fix first (`T1317_CAP=2`).
  2. `tt-project/harness/bin/fasth3-cpu bash tt-project/t1317/post1317.sh` (exports, B check, rows, crops, table, page
     in `/home/smarton/fasth3/private/head-dip`).
  3. Read the rows by RULE-DIP.txt (R0 to R3), look at the 2x crops, write the hand-off (`message`, cells
     two-pass-euler-bicubic-s42 and small-pass-euler-s42, the fix as a follow-up code task or the one next job),
     then `ttp obligation receipt o498 "<evidence>"`.
