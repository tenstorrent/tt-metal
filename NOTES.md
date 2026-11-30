# Task 1046: base 50-step H3 step cache, the 6 s start-frame cell (base-6s-keyframe)

## Rule, fixed 04:41 PST 2026-11-30, before any clip of this cell existed (never rewritten after the result)
The cell HOLDS only if all of:
- (a) `tt-project/t932/gate932.py <out>/vb off on` prints `GATE PASS` on the 20 pairs;
- (b) VBench imaging mean of all 20 pairs at or above -0.005, and neither prompt's 10-seed mean at or under -0.010
  (the 6 s text cell failed on its tracking row alone, -0.0103);
- (c) no pair at -0.010 or lower;
- (d) background: the cell does not swim by the background tool's pair and cell rule
  (`/home/smarton/fasth3/private/background-stability/TOOL`); every flagged pair gets a look;
- (e) the look at the worst three pairs and the two softest by sharpness finds no visible softening, seams,
  doubled figures or swim.
Sharpness has no line of its own in VERDICT.txt: reported beside the 6 s text cell (fail: mean -2.4%, softer on
18 of 20) and the 10 s cell (pass: mean -1.0%, softer on 13 of 20). LPIPS and PSNR are a first pass, reported, no
line. Audio: loudness, true peak and clipping of both arms, each on its own. A look by an AI on stills is said to be so.

## Set-up
- Tree: snapshot `/home/smarton/fasth3/data/t927/tree-14ba7cfd9dda` (origin/ltx-rt tip; no base image default), binaries
  of `tt-project/worktrees/t889`. Arms `off` (MINIMAX_H3_STEP_CACHE=0) and `on` (=0.06276).
- Start frames: VERDICT.txt records no start-frame cell for the base model, so each seed's start frame is frame 0
  of its cache-off 6 s text clip (`/home/smarton/fasth3/data/t927/out_cam6_f158/t2v_<cam>_s<seed>_off.mp4`), saved
  as `/home/smarton/fasth3/data/t927/cases-kf6/<cam>_s<seed>.png` (SHA256 beside them). Even seeds cam1 (pan), odd
  seeds cam2 (tracking), seeds 0-19, prompts of `tt-project/t932/cases-cam`.
- A start-frame job is the pipeline call with `image=` on a `task="t2va"` pipeline; at 6 s it runs on denoise rung 51200.
- Files (project root, `tt-project/t1046/`): `kf6.plan`, `go1046.sh` (chain, then post-processing), `chain1046.sh`,
  `run1046.sh`, `drive1046.py`, `after1046.sh`, `table1046.py`, `pairs1046.sh`, `frames1046.sh`.
- Out folder `/home/smarton/fasth3/data/t927/out_kf6_f158/`; sheets and pairs
  `/home/smarton/fasth3/private/t927-stepcache/6s-keyframe/`.
- Plan size: 40 clips, about 7 blx04 broker jobs of 600 s (one model load each), about 70 box-minutes; one more
  job (4 clips) for the e2e on a pass.

## State

Launched 04:48 PST 11-30 (run 3789), nothing rendered before that:
`ttp detach go1046 --idle-ok "waits on the blx04 broker, then on scoring" -- bash /home/smarton/fasth3/tt-metal/tt-project/t1046/go1046.sh kf6`
- pid 2573191; log `/home/smarton/fasth3/tt-metal/tt-project/state/runs/3789/go1046.log`,
  rc file `/home/smarton/fasth3/tt-metal/tt-project/state/runs/3789/go1046.rc`.
- Chain state: `tt-project/t1046/kf6.state` (job ids), `kf6.log`, `kf6.results`, `kf6.done` (0 = all 40 clips).
  One broker job at a time (600 s, preemptable); it waits behind the chains of tasks 1045, 1039 and 1029.
- device-lint on the job command passed by hand at 04:47 PST (rc 0) before the launch.
- After a box reboot or a dead driver: relaunch the same line (the chain adopts its job from kf6.state,
  the out folder resumes); note the new times.

What a result means:
- rc 0: all 40 clips exist, post-processing ran. Read `/home/smarton/fasth3/data/t927/out_kf6_f158/table.txt`
  (cell block + clauses (a)-(d) + NUMBERS line), `gate.txt`, `cam.txt`, `pick.json`, `pairs.log`
  (`CHECK 20 of 20 pairs`); sheets and pairs are in `/home/smarton/fasth3/private/t927-stepcache/6s-keyframe/`.
- rc not 0: read the log's last lines and `kf6.done`; a `.safety_stop` file means a device fault (no retry).

Exact next step: read table.txt; look at the stills (`det_*`, `over_*`, `bgstab/`) of the worst three, the two
softest and every flagged pair (say it is an AI on stills); decide clause (e); add the cell to VERDICT.txt
(VERDICTS line, cell block, TIME RECONCILED, OPEN line 148, header lines 2-3). Pass: policy + test commit on a
`-land` branch from origin/ltx-rt, host tests, e2e on the exact head (2 seeds, arms off:default, i2v, rung
51200, cases-kf6; `t927/prep927.sh <head>` first), lean lane, `ttp checks --target origin/ltx-rt`,
`ttp push --detach`, landed note, reply to sulphur (`ttp note --reply aab2592a7dfa3a9a`, facts only).
Fail: rows to sulphur on the same thread, no code change, `no_push`.
Owed either way: `ttp obligation receipt o174 "<evidence>"` once the deliverable is checked.
