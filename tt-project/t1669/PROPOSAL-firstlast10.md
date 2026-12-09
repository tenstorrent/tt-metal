# PROPOSAL: Flash 10 s first + last (1344x768), MINIMAX_H3_FLASH_FACTORED=to_qkv

Not landed, and not rendered again by task 1669 (coordinator update 14:50 EST 12-09: no device job on this cell).
Built from task 1656's clips: three seeds (44, 42, 43), hedgehog ex4, 243 frames, same noise per seed
(`noise equal True`), arm `fl1656c-qkv` against `fl1656c-base`, box yyz2-d30u08.

## Verdict by the rule written first (PICTURE-RULE.txt, ALLOW-rule.json): MISS

Full per-seed table, printed by the rule only: `RULE-fl10-qkv-1656.txt` (scatter1669.py --allow ALLOW-rule.json
on task 1656's table). Gap > 0 = the arm is worse.

Seed reads over their seed line: 4 of 3 seeds x 30 lines.

| line | seed 44 | seed 42 | seed 43 | seed line |
|---|---|---|---|---|
| 4 FUR DETAIL frame 24 (hard line 3a) | +0.02 ok | -0.07 ok | **+0.09 OVER** | 0.03 |
| 4 FUR DETAIL frame 8 (hard line 3a) | -0.04 ok | +0.10 ok | +0.04 ok | 0.11 |
| 4 beside: hair scale f120 | -0.01 ok | -0.01 ok | **+0.03 OVER** | 0.02 |
| 4 beside: edge scale f120 | +0.00 ok | +0.00 ok | **+0.02 OVER** | 0.01 |
| 5 THIN LINES eyes | -0.004 ok | **+0.058 OVER** | +0.013 ok | 0.051 |
| BACKGROUND ratio_own (hard line 3c, at most 1.10) | 0.993 ok | 1.013 ok | 0.943 ok | 1.10 |
| 6 LUMA frames 0, 8, 24, 120 (hard line 3d) | ok | ok | ok | 0.1 / 0.3 / 0.2 / 0.4 |

The hard-line miss by number is one read: fur detail at frame 24 on seed 43 (+0.09 against 0.03). The three other seed
reads over are lines of part 2 of the rule (two "beside" lines on seed 43 at frame 120, thin lines of the eyes on
seed 42 by 0.007). The three-seed means are over on 7 lines (hair and edge scale at f8, f24, f120, and head); the
rule's mean lines are for six seeds, so these are shown, not counted.
Chest fur by eye (3b): first read softer at frame 24 on every seed. The second look on the 1280 px pair sheets
could not tell arm from base on seed 42 and found the first reads over-call (EYE-cheap.txt of task 1656); seeds
44 and 43 had no second look, so by the rule the first read stands there: 3b misses on seeds 44 and 43, and
seed 42 is unclear.

## Seconds (task 1656, SEC-c3.txt): about 0.18 s a clip, not a clean comparison

| arm | call s (mean of 3) | forwards s | decode s | 1-min host load |
|---|---|---|---|---|
| base | 14.84 | 12.89 | 1.39 | 36 to 44 |
| to_qkv | 14.66 | 12.75 | 1.39 | 10 to 13 |
| to_qkv - base | -0.18 | -0.14 | -0.01 | |

The arms ran in two jobs (k1656c11-172001, k1656c31-185742) at unequal host loads, so the 0.18 s is an upper
estimate, not a measured gain. Per seed: -0.14, -0.18, -0.21 s.

## Pairs (base left, arm right)

- Chest sheets: branch `ttp/t1656-flash-factored-weights-find-the-layer-th`, `tt-project/t1656/pairs/PAIR-fl1656c-qkv-vs-fl1656c-base-s{44,42,43}-chest.png`
- Clips: `/home/smarton/fasth3/data/t1656/vid/fl1656c-qkv/` and `/home/smarton/fasth3/data/t1656/out/fl1656c-{base,qkv}`

## Recommendation

Leave first + last on the dense weights (the default, MINIMAX_H3_FLASH_FACTORED off). The cell misses hard lines
on two of three seeds (the fur number on seed 43, the chest fur by eye on seeds 44 and 43) for at most 0.18 s of a 14.8 s clip. Three more seeds would not change that: one seed over
a seed line is a miss by the rule. This is the last task of the factored weights line for this cell; nothing
further starts without the user's word.
