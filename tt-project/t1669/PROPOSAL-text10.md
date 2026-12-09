# PROPOSAL: Flash 10 s text (1344x768), MINIMAX_H3_FLASH_FACTORED=to_qkv

Not landed. Three seeds (44, 42, 43), street scene, 243 frames, 6 forwards, same noise per seed
(`noise equal True`), arm `fl1669a-qkv` against `fl1669a-base`, both arms in one job (k1669a11-203336,
box yyz2-d30u08, 12-09 16:42 to 16:47 EST). The arm logged `Flash factored: ff1 0 blocks, to_qkv 12 blocks`.
Seeds 46, 47 and 48 were not rendered: the rule is per seed and renders repeat exactly, so the seeds over
their line below settle the cell whatever three more seeds show.

## Verdict by the rule written first (PICTURE-RULE.txt, ALLOW-rule.json): MISS

Full per-seed table, printed by the rule only: `RULE-tx10-qkv-1669.txt` (scatter1669.py --allow ALLOW-rule.json
on `QUAL-fl1669a-qkv-vs-fl1669a-base.txt`). Arm / base, then the gap; gap > 0 = the arm is worse.

Seed reads over their seed line: 3, all on the luma line (hard line 3d). Three-seed means over: 0.

| line | seed 44 | seed 42 | seed 43 | seed line |
|---|---|---|---|---|
| 6 LUMA mean Y frame 0 (hard line 3d) | 70.6 / 70.9 **+0.3 OVER** | 64.9 / 64.3 -0.6 ok | 113.8 / 112.1 -1.7 ok | 0.1 |
| 6 LUMA mean Y frame 8 (hard line 3d) | 71.4 / 72.1 **+0.7 OVER** | 68.3 / 69.0 **+0.7 OVER** | 114.6 / 113.1 -1.5 ok | 0.3 |
| 6 LUMA mean Y frame 24 (hard line 3d) | 69.1 / 65.1 -4.0 ok | 76.1 / 75.8 -0.3 ok | 116.3 / 115.3 -1.0 ok | 0.8 |
| 6 LUMA mean Y frame 120 (hard line 3d) | 105.3 / 104.9 -0.4 ok | 84.0 / 84.3 +0.3 ok | 107.3 / 108.4 +1.1 ok | 4.0 |
| BACKGROUND ratio_own (hard line 3c, at most 1.10) | 0.968 ok | 0.972 ok | 0.975 ok | 1.10 |
| first pass: PCC frames, gap to 1 | +0.210 ok | +0.087 ok | +0.098 ok | 0.2202 |
| 1 FLICKER still area, own | 10.00 / 10.28 -0.28 ok | 5.14 / 5.55 -0.40 ok | 3.31 / 3.17 +0.15 ok | 1.4118 |
| 1 beside: flicker on base's still area | +0.25 ok | -0.33 ok | +0.21 ok | 1.6697 |
| 2 PULSE whole frame | 0.681 / 0.635 +0.046 ok | 0.737 / 0.660 +0.077 ok | 0.560 / 0.548 +0.012 ok | 0.159 |
| 3 HELD FRAMES % | 0 / 0 ok | 0 / 0 ok | 0 / 0 ok | 0 |
| swim px a frame | -0.020 ok | -0.015 ok | -0.005 ok | 0.112 |
| camera px a frame | -0.43 ok | +0.06 ok | +0.07 ok | 0.44 |

The misses are three reads of mean brightness in the first frames, each under 1 grey level out of 255: seed 44
at frame 0 (+0.3 against 0.1) and at frame 8 (+0.7 against 0.3), seed 42 at frame 8 (+0.7 against 0.3). The
gaps go both ways across seeds and frames (-4.0 to +1.1), and the three-seed means at frames 0, 8 and 24 are
negative (the arm is brighter on average). The arm paints a different scene from the same noise (frames match
base at PCC 0.79 to 0.91; other mannequins in the shop window on seed 44), so these gaps read as scene scatter,
not as a steady darkening. The rule's seed lines for text are the signed largest fall of the pair that differs
only in rounding (fl1634ah2-bal against fl1634ah1-base, task 1634's clips) and are tight in the first frames; the
rule is not rewritten after the numbers, so the cell misses.

By eye, on the pair sheets of each seed (frames 0, 8, 24 and 120, 1280 px wide, each arm at half size) and on
five stills of the pair pages; the sheets of seeds 42 and 43 were read after the numbers, and the videos were
not watched: the arm looks as sharp as base on all three seeds, with no visible darkening, seams or artifacts.
The background number agrees (ratio 0.97).

## Seconds (SEC-a1.txt): 0.09 to 0.15 s a clip, at unequal loads

Both arms in one process each, one warm untimed clip first, then three timed clips.

| arm | call s (seeds 44, 42, 43) | mean | forwards s | decode s | 1-min host load |
|---|---|---|---|---|---|
| base | 14.005, 13.795, 13.878 | 13.893 | 12.177 | 1.397 | 44 to 49 |
| to_qkv | 13.775, 13.696, 13.757 | 13.743 | 12.076 | 1.386 | 10 to 12 |
| to_qkv - base | -0.230, -0.099, -0.121 | -0.150 | -0.100 | -0.012 | |

One forward: 2.0280 s base, 2.0123 s to_qkv, so 6 forwards save 0.094 s (the forwards column reads 0.100 s).
The other 0.05 s is spread over text (-0.021), set-up (-0.008), decode (-0.012), after (-0.006) and audio
(-0.002): parts the arm does not change, so they are load, not gain. The base arm ran while the host was busier
(load 44 to 49 against 10 to 12), which favours the arm. The job with the arms in the opposite order was not
spent on a cell that misses, so the gain is a range: 0.09 s (the forwards alone) to 0.15 s (whole call), not
confirmed at equal loads. The 0.10 s line is not shown to hold.
(Beside it, not counted: the base arm of job 202653, which lost its to_qkv arm at device open, read 13.854 s
at load 6 to 7, 0.11 s over the arm.)

Beside the earlier jobs: both layers together gave 0.54 s on text (task 1634), so to_qkv alone (0.09 to
0.15 s) is about a quarter of it or less. On first + last, to_qkv alone gave 0.18 s and ff1 alone 0.32 s (task
1656), against 0.69 s for both layers in task 1634's job and 0.45 s in task 1656's own. to_qkv is the smaller
part on both clip types. ff1 alone was not measured on text. No contradiction.

These rows are not like for like with Parshwa's 13.54 s: the job body sets MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
and the first clip of each process is left out.

Gap: 13.89 s base against the 8.0 s target (5.9 s over); with to_qkv 13.74 s (5.7 s over). Parshwa's text
clip: 13.54 s.

## Pairs (base left, arm right, labelled, 1280 px wide)

- Sheets, frames 0, 8, 24 and 120 of each seed: `pairs/PAIR-fl1669a-qkv-vs-fl1669a-base-text-s{44,42,43}.jpg`
- Pages with the difference under the pair (blx04):
  `/home/smarton/fasth3/data/t1669/post/fl1669a-qkv-vs-fl1669a-base/look/mos-n243-fx-t-s{44,42,43}-page.mp4`
- Clips (blx04): `/home/smarton/fasth3/data/t1669/out/fl1669a-{base,qkv}/`

## Recommendation

Leave text on the dense weights (the default, MINIMAX_H3_FLASH_FACTORED off), and end the factored weights line
here. The switch is read once at load and text shares its weights with first + last, which misses a fur line
(PROPOSAL-firstlast10.md), so a default flip would factor both. The gain is 0.09 to 0.15 s of a 13.9 s clip,
about 1%, against a gap of 5.9 s to the target. The switch is not on ltx-rt: its code (the option in
linear.py, the fold at load, the switch and their tests; 3 commits on ltx-rt 29a433ebbce3, 346 added lines)
is kept as the local tag `archive/t1669-flash-factored-qkv-ee99b3368114` on the project host, not pushed.

If the user wants it anyway for text alone: the luma lines for text would have to be judged on the six-seed
means or on scatter between two base renders of other seeds (a rule change, the user's call), the seconds
confirmed with the arms in the opposite order, and the weights of the two clip types loaded apart.
