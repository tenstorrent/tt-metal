# Task 1294: the three cells of task 1280 the daemon counted as missing

Run 4693, 2026-12-03 20:33 PST onward. No device job, no code change, nothing pushed.

## What was asked
cells: w-erosmax-8plus3, w-mystic-8plus3, vbench-pair (the 8+3 Euler-against-LCM pair of user message id 2955).

## What was found
The three cells were finished in task 1280 under other names: `w-8plus3-euler` (both models) and `vbench`.
The daemon's cells line was renamed by the update of message id 2955, so the hand-off of task 1280 did not match it.
Nothing was re-rendered here (the spec says finished cells are not rerun).

Checked read-only in this run, in /home/smarton/fasth3/private/stream-split/euler/web-8plus3/:
- RULE-8P3.txt: first 4524 bytes sha256 2432f7da...590aace, whole file 76313271...5d675567e (as task 1280's notes say).
- TABLE-8P3.txt: H, T, B rows for the 3 cells of each model, verdict lines, look sections, VBench section.
- clips/: 12 exports (6 per model: 2p and 2e at ex4 s44, ex4 s42, ex2 s44).
- crops/: 30 PNGs (per model and cell: f6, f12, f24, head, luma). pairs/: 18 MP4s (pair, head, diff).
- rows/vb/: 12 logs, each with one `VB {json}` line; rows/vbench.txt holds the per-cell and mean rows.
- Broker logs 2026-12-04_004120_542.log and 2026-12-04_004214_543.log: EXIT CODE 0, post-job health gate OK.

## Result per cell
- w-erosmax-8plus3: MISS by RULE-8P3 (blx04 job 542, ltx-rt 51a4e808fa4c). Head dip px f1-8, LCM | Euler:
  ex4 s44 13 | 0, ex4 s42 0 | 18, ex2 s44 23 | 14.
- w-mystic-8plus3: MISS by RULE-8P3 (blx04 job 543, same head). ex4 s44 14 | 0, ex4 s42 0 | 16, ex2 s44 24 | 8.
- vbench-pair: 12 of 12 clips scored. Mean of 3 cells, Euler minus LCM: ErosMax subject +0.0071, background +0.0093,
  imaging +0.0041, motion 0.0000; Mystic 0.25 subject -0.0071, background -0.0119, imaging -0.0094, motion +0.0012.

No request key goes to serving; LCM 8+3 stays as served.

## Next step
None for this task. The open proposal (where the dip enters under Euler) is in task 1280's hand-off and needs an order.
