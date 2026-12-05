# t1357: old Eros at 4 forwards on the new step grid (g31) against served, 10 seeds

State at 13:20 PST 12-05 (run 4922): finished. No device job is left to run and none may start (two used: the stop
condition). Nothing was sent to sulphur: two rule lines miss.

## What ran

- Rule, written before any render: `/home/smarton/fasth3/private/blur-olderos/RULE-GRID10.txt` (08:48 PST, never rewritten).
- Step 1 (tone lift): served old Eros clips of task 1332, raw against as served (as8), seeds 44 42 43. Luma offset at
  frames 8 / 24 / 120: raw -4.3 / -4.5 / -4.6, as8 +0.4 / -0.1 / -0.3, serving's own clips -0.7 / -0.9 / -0.8,
  TT Console -0.8 / -1.2 / -1.1. Serving's tone lift accounts for the brightness gap.
- Renders: blx04 broker jobs 003 (513.5 s, 'plan not all kept, resumable', no error) and 012 (the rest), `-t 600`,
  one model load each; 20 clips, seeds 42-51, sv and g31 from the same noise (noise sha equal per seed).
- Post step (`post1357.sh`): exports raw / as8 / sharp, rows, pairs, sheets, the scoring list (60 VBench rows through
  `fasth3-score`, exabox CPU jobs 258643, 258665, 258686 in `tt-project/exabox/JOBS.md`), `TABLE.txt` at 13:05 PST.
- Second views added in run 4922: `chest1357.py` (the chest-fur window BOX=270,520,120,90 of the coordinator's update
  of 12:15 PST, `CHEST.txt`, `chest-look.txt`) and `motion1357.py` (a flow count beside dynamic_degree, `MOTION.txt`).

## Result (all under `/home/smarton/fasth3/private/blur-olderos/grid10/`)

`TABLE.txt`: a1 holds, **a2 MISSES**, b holds, c1 holds, c2 holds, d holds, e1 raw holds, e1 as8 holds, f holds,
**g MISSES**, h holds (an AI look). Outcome line: no note to sulphur; rows, pairs and a proposal.

- a2: the head travels further in frames 1-8 on 7 of 10 seeds (43 44 45 46 47 48 51; limit 5). Mean travel 32.1 -> 34.7 px.
- g: dynamic_degree 0.80 -> 0.50 (limit -0.10); seeds 43, 44, 47 go from dynamic to static. The other four dimensions
  hold (within 0.004). `MOTION.txt`: pairs over 18 px 24.4 -> 22.1 of 80 (x0.91), median pair score x0.92: a small real
  loss of motion on clips that sit at VBench's threshold of 20 pairs in both arms.
- d: head-window fur detail raw, frames 8 / 24 / 120: served 1.15 / 1.36 / 1.24, g31 1.55 / 1.72 / 1.46, TT Console
  2.39 / 2.45 / 2.31 (line 2.09 / 2.15 / 2.01). Chest fur: served 1.16 / 1.39 / 1.26, g31 1.33 / 1.62 / 1.55, Console
  1.91 / 2.64 / 1.60. An improvement at no cost in seconds, never a pass of the blur rule.
- c: flicker ratio fur 0.928, whole 0.908; f: leaves 0.784.
- e: luma raw served -4.0 / -4.2 / -4.5, g31 -2.1 / -2.4 / -3.2 (e2 raw misses on the bright side); as8 served
  +0.3 / -0.1 / -0.5, g31 -0.1 / -0.3 / -1.2 (e2 as8 holds).
- Seconds per clip: served 9.55, g31 9.59; denoise + decode 8.84 / 8.88; gap to 8.0 s +0.84 / +0.88; denoise g31 - served +0.027 s.

## Reading

Same 4 forwards, but g31 evaluates the model at sigma 0.999, 0.951, 0.799, 0.279 where served does at 0.999, 0.972,
0.922, 0.799: one forward moves from the high-noise part (pose and motion) to the low-noise end (detail). The detail
gain is as large on the seeds that kept their motion flag, so lost motion does not explain it.

## Next step (a follow-up, not this task)

One same-noise read of two untested same-cost grids that keep the last step from sigma 0.279 and served's opening:
`0 8 16 31 32` (served's first two steps bit for bit) and `0 8 24 31 32` (served's first step), 10 seeds each, against
the kept served and g31 clips, by the same rule file unchanged; a2 and g are the lines to watch. origin/ltx-rt has no
key for a PDD node list (`_build_schedulers` calls `comfy_h3.pdd_step_indices(contract, steps - 1)`): a grid that holds
every line needs a code task before sulphur can serve it.

## Ledger

Machine changes #7409 (`/home/smarton/fasth3/data/t1357`) and #7410 (the `grid10` folder) on blx04.
