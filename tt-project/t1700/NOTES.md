# Task 1700 notes (Flash 10 s text: LoFi attention on forwards 4-6 and 3-6)

## State (run 6579, 08:55 EST 2026-12-10)
- Step 0 done: stop line of flash-look-1210/rows/VBENCH.txt not hit (arm C - stock: imaging quality -0.0028/-0.0056/-0.0058,
  motion smoothness -0.0008/-0.0009/-0.0005 on seeds 44/42/43). Spend sum of tasks 1491, 1686, 1692, 1694, 1693: $182.71
  (re-read 1693's final spent_usd at hand-off).
- Step 1: this folder is a copy of task 1693's toolkit (worktree t1693, folder tt-project/t1693), names 1693 -> 1700.
  Commit 1 = the pure renamed copy. Commit 2 = the arm list (below). RULE.md is final in commit 2, before any clip.
- No device job sent yet.

## Design of the arm list (additive; old arms and stages stay defined, unused)
- Arms: lofi-456 (MINIMAX_H3_SDPA_LOFI_FORWARDS=4,5,6; arm E), lofi-3456 (3,4,5,6; arm F); labels fl1700a-stock,
  fl1700a-lofi-456, fl1700a-lofi-3456.
- Stage e1 (yyz2-c21u08): one job, stock + E + F, case mos-n243-f6-t, seeds 44 42 43; then the stock compare against
  task 1693's stock (/home/smarton/fasth3/data/t1693/out/fl1693a-stock; latent, frames, audio).
- Stage e2 (yyz2-c21u08; coordinator update 08:49 EST): second text scene, static background under slow camera motion,
  stock + C (5,6) + E + F, seed 44 (42 if room); BACKGROUND block + note. Data read only.
- Stage s1 (yyz2-d30u08): blocks A C E F A C E F (A stock, C 5,6, E 4,5,6, F 3,4,5,6), label fl1700s-blocks.
- Launch: BOX1700=yyz2-c21u08 LOCKMAX1700=7200 ttp detach <name> --idle-ok "waits on the lane lock" --
  tt-project/t1700/chain1700.sh e1 e2 pic ; BOX1700=yyz2-d30u08 LOCKMAX1700=7200 ttp detach <name> --idle-ok ... --
  tt-project/t1700/chain1700.sh s1 ; probe: tt-project/t1700/probe1700.sh <detach name>.

## Coordinator update 08:49 EST
- 1693's review passed; rows stand. (B) judge only by RULE.md, print no HOLD/MISS words of the 1634 branches; after ROWS
  trim dead parts if under 15 min (build script, LightX2V/HyperFlow branches, hedgehog path). (C) by-eye read from the
  played pairs before the numbers table; say in the rows how it was made.

## Next step
Apply the arm-list edits, selftest + dry + killscan, commit 2, box pre-checks, launch the two chains, hand off waiting.
