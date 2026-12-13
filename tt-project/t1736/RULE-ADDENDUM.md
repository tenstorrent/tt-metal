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
