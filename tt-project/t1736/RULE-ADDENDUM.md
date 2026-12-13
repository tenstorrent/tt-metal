# Task 1736: addendum to the rule of task 1700, written 2026-12-12 22:40 PST, before any clip of this task exists

The rule is `tt-project/t1700/RULE.md` (it points to `RULE-1686.md`; numbers in `ALLOW-rule.json`, cell `tx10`),
unchanged: per seed, never a mean; flicker under one encode; the background line.

This addendum only names the arms it is read on, each against the stock arm (`fl1736-stock`) of the same job on the
same box, case `mos-n243-f6-t` (Flash, text alone, 243 frames, 1344x768, 6 forwards), seeds 44, 42, 43, same noise:

- `fl1736-sol6`: the author's SOL setting in our tree: Sol-Attn on every transformer block of all 6 forwards,
  tau 1.25 (`H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=0`, and the driver's `T1736_SOL_ALL=1`, which leaves
  no block dense).
- `fl1736-lofi3456`, if it runs: `MINIMAX_H3_SDPA_LOFI_FORWARDS=3,4,5,6`.

## Added 2026-12-12 23:36 PST, before any clip of these arms exists (coordinator's update of 23:22 PST)

Same rule, unchanged, each arm against `fl1736-stock` from the same noise on the same box:

- `fl1736-sol5d1`, case `mos-n243-f6-t`, seeds 44, 42, 43, cell `tx10`: the author's setting with the first forward
  dense (`H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=1 T1736_SOL_ALL=1`): forwards 2-6 sparse on every block.
- `fl1736-sol6lofi`, case `mos-n243-f6-t`, seeds 44, 42, 43, cell `tx10`: `fl1736-sol6` with
  `MINIMAX_H3_SDPA_LOFI_FORWARDS=3,4,5,6` on top.
- `fl1736-sol6t10`, case `mos-n243-f6-t`, seeds 44, 42, 43, cell `tx10`: `fl1736-sol6` with tau 1.0 in place of 1.25
  (`H3_SOL_TAU=1.0`; added 2026-12-12 23:41 PST, before any of its clips exists).
- `fl1736-sol6`, case `ex4s-n243-f6-e` (first + last picture), seeds 44, 42, 43, cell `fl10`.

## Added 2026-12-13 00:14 PST (coordinator's update of 00:05 PST, message id 5143): how rows are judged from here on

The first rule and every row judged by it stay as they are (the text table of `fl1736-sol6`, read 23:25 PST 12-12:
OVER, 19 seed reads). Written before these are read: the first+last table of `fl1736-sol6` (no first+last clip of
seeds 42 and 43 exists yet), the rule tables of `fl1736-sol6t10` and `fl1736-sol5d1`, and any VBench row not yet in
`post/vb/` at 00:14 PST.

Text jobs (case `mos-n243-f6-t`; no picture pins the scene, so the arm may be another sample of the prompt):
- No same-noise line (PCC, luma against stock, crops beside stock are not judged).
- The arm is judged on its own against stock's own range over seeds 42, 43, 44, per seed, never a mean. Lines:
  flicker on the clip's own still area, whole-frame pulse, held frames, sharpness (the clip's own detail measure at
  frames 8, 24, 120), background swim in px a frame on the clip's own mask, VBench imaging quality, motion smoothness,
  subject consistency and background consistency, and one line on whether the clip does what the prompt says.
- A line holds on a seed when the arm's value is inside stock's range over the three seeds or on its better side.
  It misses when it is on the worse side of the worst stock seed; the miss is given as the distance from that seed.
  No allowance is added. A measure that has no value on a seed (no still area) is written `n/a`, not a hold.
- An arm that keeps stock's scene (`fl1736-sol5d1`) also gets its same-noise lines by the first rule, marked extra.

First+last jobs (case `ex4s-n243-f6-e`, the stream clip shape; the pictures pin the scene, so stock is a fair twin):
- Seeds 42, 43, 44, the arm against stock from the same noise, every line of the first rule as written (cell
  `fl10` of `tt-project/t1700/ALLOW-rule.json`), per seed.
- Plus the match of the last frame with the end picture: the rule's line `7 LAST FRAME vs last picture dB`, each
  arm's value given beside the other on each seed.
- The verdict is per job kind: this row alone says whether the setting can go to first+last serving.

## 01:04 PST 12-13: the forwards sweep (message id 5176), written before any of its clips is opened
Arms, first+last (hedgehog start + end picture, ex4s-n243-f6-e), same noise as stock, seeds 42, 43, 44, stock rendered in the same job:
the author's setting (Sol on every block, sinks, pooled) on forwards 3-6, 4-6 and 5-6 only, the forwards before them dense, each at
tau 1.25 and at tau 1.0: fl1736-sol36, fl1736-sol46, fl1736-sol56 (H3_SOL_DENSE_STEPS=2, 3, 4, H3_SOL_TAU=1.25) and fl1736-sol36t10,
fl1736-sol46t10, fl1736-sol56t10 (the same at H3_SOL_TAU=1.0). Judged as every first+last arm of this file: task 1700's rule table
against stock per seed with its allowance (flicker on the sign text and leaves areas, pulse of the still area, held frames, fur and
thin lines, luma, last frame against the end picture, background), seconds per clip from the same job as stock. Seed 42 is read first for
all six; the best arm is the fastest one that holds flicker, pulse and the fur lines, else the one with the fewest reads over. Nothing
is dropped or re-read after the clips are opened.
