# Task 1656: Flash factored weights, cheap checks. Nothing landed. Proposal with pairs

Written 2026-12-09 14:25 EST. Rule: [PICTURE-RULE.txt](PICTURE-RULE.txt) (written before any new clip, never rewritten).

## Answer

No arm keeps the hard lines of the rule, so nothing landed and `MINIMAX_H3_FLASH_FACTORED` stays off.
The fur loss is not one layer's: each layer alone costs a third or less of what both cost together.
`ff1` costs more than `to_qkv`. `to_qkv` alone is the closest to the base, and it saves the least time.

## Clips

10 s first + last, hedgehog ex4, 1344x768, 243 frames, 6 forwards, seeds 44, 42, 43, same noise, same tree
(6cee4bafa804), same box (yyz2-d30u08). Each arm against the base without factored weights.

## Hard lines, per seed

Gap = base minus arm; plus means the arm is softer or darker. Seeds in the order 44 / 42 / 43. **Bold** = over the line.

| arm | fur detail frame 8 (seed line 0.11) | mean (0.05) | fur detail frame 24 (seed line 0.03) | mean (0.02) | brightness falls over their line | background (at most 1.10) | verdict |
|---|---|---|---|---|---|---|---|
| both layers, bf16 between | +0.11 / **+0.19** / +0.06 | **+0.12** | **+0.10** / **+0.10** / **+0.13** | **+0.11** | frame 0 seed 43 (+0.2) | 1.09 / 0.83 / 1.05 | miss |
| both layers, float32 between | +0.01 / +0.04 / +0.10 | +0.05 | +0.03 / +0.01 / **+0.06** | **+0.033** | frame 0 seed 43 (+0.3); frame 24 seeds 44, 42 (+0.3); frame 120 seed 42 (+0.7) | 1.00 / 0.94 / 1.08 | miss |
| `ff1` only | -0.06 / **+0.13** / +0.04 | +0.037 | -0.01 / **+0.07** / +0.02 | **+0.027** | frame 0 seed 43 (+0.2); frame 120 seed 43 (+0.6) | 1.04 / 1.02 / 1.02 | miss (seeds 42, 43) |
| `to_qkv` only | -0.04 / +0.10 / +0.04 | +0.033 | +0.02 / -0.07 / **+0.09** | +0.013 | none | 0.99 / 1.01 / 0.94 | miss (seed 43, frame 24) |

Brightness lines per seed: frame 0 0.1, frame 8 0.3, frame 24 0.2, frame 120 0.4 grey levels.

Other lines over (read beside, not hard lines):
- both layers, bf16 between: text flicker seed 43, eye lines seed 43, frame 0 against the start picture on every seed (0.10 to 0.31 dB).
- both layers, float32 between: text flicker on every seed, leaves flicker on two, held frames on seed 43 (14 % against 8 %), last frame against the last picture on seeds 44 and 43 (0.33 dB), fur at frame 120 on seed 43 (+0.25).
- `ff1` only: fur at frame 120 on seeds 44 and 43 (+0.20, +0.18), text flicker on two seeds, frame 0 against the start picture on seeds 42 and 43.
- `to_qkv` only: eye lines seed 42, hair and edge detail at frame 120 on seed 43.

Full per-seed tables: [both layers](tables/QUAL-fl1656c-fac-vs-fl1656c-base.txt),
[float32 between](tables/QUAL-fl1656c-wide-vs-fl1656c-base.txt), [ff1 only](tables/QUAL-fl1656c-ff1-vs-fl1656c-base.txt),
[to_qkv only](tables/QUAL-fl1656c-qkv-vs-fl1656c-base.txt).

## Which layer costs the fur

Mean fur gap at frame 8 / frame 24:

| arm | frame 8 | frame 24 |
|---|---|---|
| both layers, bf16 between | +0.12 | +0.11 |
| both layers, float32 between | +0.05 | +0.033 |
| `ff1` only | +0.037 | +0.027 |
| `to_qkv` only | +0.033 | +0.013 |

- The large loss needs both layers factored with the bf16 value between the two matmuls. A float32 value between them
  removes more than half of it, but brightness then falls at frame 24.
- `ff1` alone costs more: fur at frame 120 (+0.15 mean) and brightness on seed 43.
- `to_qkv` alone has no mean loss we can tell from zero. Its seeds scatter by about 0.08 around +0.013 at frame 24
  (rounding-only arms scatter by 0.03), so one seed crosses the seed line.

## Seconds

Call seconds of the 10 s first + last clip, warm, mean of three seeds, yyz2-d30u08. The jobs ran at different host
loads, so the savings are not a clean A/B.

| arm | seconds | 1-minute load | against base | a forward |
|---|---|---|---|---|
| base | 14.84 | 36 to 44 | | 2.148 |
| both layers, bf16 between | 14.39 | 17 to 18 | -0.45 | 2.080 |
| both layers, float32 between | 14.38 | 5 | -0.46 | 2.079 |
| `ff1` only | 14.52 | 7 to 8 | -0.32 | 2.099 |
| `to_qkv` only | 14.66 | 10 to 13 | -0.18 | 2.125 |

Base clip: 6 forwards x 2.148 s = 12.89 s, text 0.14, start and last picture 0.17, set-up 0.08, after 0.02, audio 0.06,
decode 1.39, rest 0.09: 14.84 s. Files: [c1](tables/SEC-c1.txt), [c2](tables/SEC-c2.txt), [c3](tables/SEC-c3.txt).

## Pairs

Base left, arm right, 1280 px wide, chest crop, frame 8 over frame 24.

| arm | seed 44 | seed 42 | seed 43 |
|---|---|---|---|
| both layers, bf16 between | [pair](pairs/PAIR-fl1656c-fac-vs-fl1656c-base-s44-chest.png) | [pair](pairs/PAIR-fl1656c-fac-vs-fl1656c-base-s42-chest.png) | [pair](pairs/PAIR-fl1656c-fac-vs-fl1656c-base-s43-chest.png) |
| both layers, float32 between | [pair](pairs/PAIR-fl1656c-wide-vs-fl1656c-base-s44-chest.png) | [pair](pairs/PAIR-fl1656c-wide-vs-fl1656c-base-s42-chest.png) | [pair](pairs/PAIR-fl1656c-wide-vs-fl1656c-base-s43-chest.png) |
| `ff1` only | [pair](pairs/PAIR-fl1656c-ff1-vs-fl1656c-base-s44-chest.png) | [pair](pairs/PAIR-fl1656c-ff1-vs-fl1656c-base-s42-chest.png) | [pair](pairs/PAIR-fl1656c-ff1-vs-fl1656c-base-s43-chest.png) |
| `to_qkv` only | [pair](pairs/PAIR-fl1656c-qkv-vs-fl1656c-base-s44-chest.png) | [pair](pairs/PAIR-fl1656c-qkv-vs-fl1656c-base-s42-chest.png) | [pair](pairs/PAIR-fl1656c-qkv-vs-fl1656c-base-s43-chest.png) |

The worst pair (both layers, seed 42):

![both layers, seed 42](pairs/PAIR-fl1656c-fac-vs-fl1656c-base-s42-chest.png)

The closest pair that still misses (`to_qkv` only, seed 43):

![to_qkv only, seed 43](pairs/PAIR-fl1656c-qkv-vs-fl1656c-base-s43-chest.png)

## The chest read by eye

My reads are in [EYE-cheap.txt](EYE-cheap.txt), each written before its numbers. They say "softer at frame 24 on
every seed" for all four arms, also where the number says the arm is sharper. A second look at two pairs did not
confirm them for `to_qkv` only: at this size I cannot tell that arm from the base. So my eye does not separate the
arms. The verdicts above rest on the numbers, and the pairs are here for your own look.

## Proposal

1. Land nothing now. Both layers together soften early fur, with either value between the matmuls.
2. The one arm worth six seeds is `to_qkv` only: about 0.18 s a clip, no brightness fall, background kept, fur within
   the lines on seeds 44 and 42. It needs seeds 46, 47, 48 on first + last and the text clip before it can be judged
   by the six-seed means. By the seed line of the rule it misses today.
3. `ff1` only saves more (0.32 s) but misses on two of three seeds, so it is not worth six seeds as it is.

The code for the layer choice is kept, not landed: tag `archive/t1656-flash-factored-fold-9bde64099fa8` (ltx-rt
1eb139608025 plus four commits, 102 CPU tests pass), in the project's repository on the project host.
