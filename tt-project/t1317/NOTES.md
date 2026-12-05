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

04:10 PST 12-05 (hand-off of run 4802, status done):
- The one job ran: blx04 broker job 723 (03:42:12 PST start, 209.8 s on the device, exit 0), all 8 clips (the 3 required
  and the 5 seed-44 arms), every record with no warnings. Clips and records: `/home/smarton/fasth3/data/t1317/out/v1t/`.
- Post done (`post1317.sh`, rc 0, 03:53 PST): `/home/smarton/fasth3/private/head-dip/` holds `TABLE-DIP.txt`, `index.html`
  (playable clips), `clips/`, `rows/`, `crops/` (2x fur crops, `sheet-s42.png`, `sheet-s44.png`), `head/` (strips and
  head clips), `check.json`.
- Reading by RULE-DIP.txt: **R1, the dip enters in the small pass.** Head dip D px (export = lossless frames):
  C42 18, A42 (cell two-pass-euler-bicubic-s42) 14, B42 (cell small-pass-euler-s42) 18, U42 17; seed 44 Euler A44 0,
  B44 0 (task 1280's R44 0); seed 44 LCM BL44 12, CL44 13, UL44 12, AL44 17. B's latent is byte-equal to the small-pass
  latent of C and A (both seeds, both samplers). No arm removes the dip; no key goes to serving.
- Information outside the rule (`onepass1317.py`, `rows/onepass-1191.json`, `ONEPASS-1191.txt` in the result folder):
  task 1191's saved one-pass 1344x768 Euler clips of the same picture read D 0 at seed 42 (same first noise sha as this
  job) and D 0 at seed 44 (no record file for seed 44, so its noise is not confirmed).
- What the crops and strips show (read by the worker, no person has watched): in the ducking clips the hedgehog keeps
  its eyes shut through frames 0-4 while the head sinks, then rises; in the others the eyes open by frame 2 and it rises
  at once. The fixed fur window no longer holds the same fur at frames 12 and 24 (the character moves).
- The fix: the job names the place (`_denoise_lowres` in `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py`,
  the 896x512 render), not the change; no small commit to name yet. The one next job (a follow-up in the hand-off, not
  started): the dip rate over 10 seeds, one pass at 896x512 against 1344x768, Euler and LCM, and the small pass at 3/4.
- No further device job belongs to this task (the spec says one job; the chain's cap is 1).
