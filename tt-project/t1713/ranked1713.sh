#!/bin/bash
# t1713: writes the ranked table /home/smarton/fasth3/data/t1713/RANKED.md from the rows on disk (model-free, safe to rerun).
D=/home/smarton/fasth3/data/t1713; O=$D/RANKED.md
pull() { [ -s "$1" ] && grep -a "$2" "$1" | cut -c1-320 || echo "(no rows yet: $1)"; }
{
cat <<'T'
# Flash 10 s clip (243 frames, 1344x768, 6 forwards) toward 8.0 s on the device: the ranked list (task 1713)

Tree ba296b215de6 on build f1d42f712847, one model load as served (a rung every 2048 rows, traced), warm clips only, same noise per seed. Rule: tt-project/t1713/RULE.txt (written before the clips; addenda dated).

## Today's seconds and the gap

| clip | s a clip | steady forward | gap to 8.0 s |
|---|---|---|---|
| first+last as served (77925 rows padded to 79872) | 16.54 (seed 44), 16.22 (seed 42) | 2.41-2.42 s | 8.2-8.5 s |
| first+last, short prompt (77690 rows, rung 77824) | 15.44 | 2.22 s | 7.4 s |
| text (73475 rows, rung 73728) | 14.47 | 2.04 s | 6.5 s |

Reconcile, first+last as served, seed 44: 6 forwards x 2.41 = 14.46 s, set-up before forward 1 0.10 s, text encoder 0.42 s (0.02 s when the prompt is cached), start/last picture encode 0.16 s, audio decode 0.06 s, VAE decode 1.28 s: 16.48 s of 16.54 s; residue 0.06 s (latents to host, unpatchify, denormalize).

## Ranked: every cut with seconds a clip (measured unless marked), and its verdict

| # | cut | saved s a clip | verdict | source |
|---|---|---|---|---|
| 1 | 4 forwards at 1/2 size, the learned upscaler, 2 full size (arm l4) | 6.75 (8.20 against 14.96 s) | MISS: background 1.139 / 1.002 / 1.140 of stock (bar 1.10), flicker, pulse, fur, frame 0 and last miss on 3 seeds; VBench held. Shelved | this task, arms/l4/ROWS-l4.md |
| 2 | 3 at 1/2, upscaler, 3 full (l3) | 4.94 (10.11 against 15.04 s) | MISS: background 1.294 / 1.003 / 1.379, flicker, pulse, frame 0 and last; VBench held. Shelved | this task, arms/l3 |
| 3 | the author's SOL setting: sparse attention on every block of all 6 forwards, tau 1.25 (text clip; not measured by this task) | 4.5-4.6 on text (9.35 / 9.38 / 9.56 against 13.99 / 13.94 / 14.04 s, seeds 42 / 43 / 44, box yyz2-d35u02); first+last seed 44: 3.85 (11.21 against 15.06 s) | picture lines with task #1736, verdict not yet written. Its first table (23:19 PST 12-12) reads over the allowance: background 1.246 / 1.113 of stock on seeds 44 / 42 (bar 1.10, seed 43 no read), luma over on 2-3 seeds, 19 seed reads and 9 means over | task #1736, /home/smarton/fasth3/data/flash-sol/post/RULE-fl1736-sol6-vs-fl1736-stock.txt |
| 4 | 4 forwards instead of 6 (first+last) | 4.5 | miss, picture lines 3 seeds | tasks 1616, 1624 |
| 5 | VSA 0.9 | 4.2-4.7 | miss | task 1474 |
| 6 | 2 at 1/2, upscaler, 4 full (l2) | 3.07 (11.97 against 15.04 s) | MISS: background 0.889 / 1.361 / 1.083, flicker 3 seeds, luma 2 seeds; VBench held. Shelved | this task, arms/l2 |
| 7 | Sol sparse attention | 2.5-3.0 | miss, flicker 3 seeds | task 1581 |
| 8 | 2 at 2/3, upscaler, 4 full (m2) | 2.34 (12.72 against 15.06 s) | MISS: background 0.902 / 1.621 / 1.028, flicker 3 seeds; VBench held. Shelved | this task, arms/m2 |
| 9 | low-fidelity attention on all six forwards | 2.06 | miss 3 seeds | task 1491 |
| 10 | first forward at 2/3 plus low-fidelity forward 6 | 1.80 | miss, background seed 43 | task 1693 |
| 11 | low-fidelity forwards 3-6 | 1.31 | miss | task 1700 |
| 12 | first forward at 2/3 | 1.12 | miss, background seed 43, head dip | task 1693 |
| 13 | block table floor at the served first+last rung (first+last and stream clips only) | 1.04 measured at the side rung 78848 (15.28 against 16.32 s a clip, the forward 2.259 against 2.409 s); at 79872 itself the same entry, not run by this task | GAIN by the 0.3 s bar; twin bytes equal, kernel builds 0. Picture: a different padded length is a different picture (seed 42 misses line 5), so the change is 79872 on the floor list, where the length stays as served. Code task #1738 owns it with its own pair on seeds 42-44 | this task, floor/ROWS-floor.md |
| 14 | low-fidelity forwards 4-6 | 0.97 | miss | task 1700 |
| 15 | low-fidelity forwards 5-6 | 0.63 | miss, VBench imaging 2 seeds | task 1700 |
| 16 | softmax without its own max pass (same bytes) | ceiling 0.59-0.63, estimated | no design yet | task 1643 |
| 17 | attention split by tile rows per core (same bytes) | up to 0.68, likely half, estimated | no design yet | task 1685 |
| 18 | rung 73,728 for text clips | 0.55 | landed | 6922546cce57 |
| 19 | factored low-rank weights | 0.54 | miss, luma | tasks 1634, 1669 |
| 20 | even deal of Q chunks / balanced pins | 0.30-0.36 | miss | tasks 1684, 1633 |
| 21 | low-fidelity forward 6 | 0.15-0.22 | picture held, VBench a hair lower; key landed unset | tasks 1694, 1700 |
| 22 | max pass fixed cost (same bytes) | 0.15-0.19 estimated | not built | task 1685 |
| 23 | early K/V gather (same bytes) | up to 0.15 estimated | not built | tasks 1491, 1685 |
| 24 | VAE decode: fold small ops, skip thrown-away frames, host tail (same bytes) | 0.05-0.15 estimated | not built | task 1698 |
| 25 | padded to 78848 instead of 79872, no table floor | 0.11 (0.22 seed 44, 0.00 seed 42) | no gain by the 0.3 s bar; the forward is 2.418 against 2.414 s | this task, padw/ROWS-pad-w.md |
| 26 | attention state in L1; lighter set-up per K chunk; AdaLN gather (same bytes) | 0.09 + 0.04-0.08 + 0.01-0.04 estimated | not built | tasks 1685, 1690, 1637 |
| 27 | served prompt padded 101 rows shorter (o690 test a) | 0 | not possible: the 77925 rows hold no pad; only real prompt tokens could go. Not rendered | this task, code read |
| 28 | a rung at 77952 or 78080 (o690 test b) | 77952: not a possible rung (multiples of 256 rows only); 78080: 0.09 (16.24 against 16.33 s a clip, the forward 2.418 against 2.404 s) | no gain: 78080 costs the slow forward. The step is the floor list, not a length | this task, rungb/ROWS-rungb.md |

## The gap left

First+last as served is 16.54 s (text 14.47 s); the target is 8.0 s. Row 13 brings first+last and stream clips to about 15.5 s (measured 1.04 s at 78848; the 79872 change is with code task #1738). The same-bytes rows 22-26 bring it to about 15.1 s (15.0 s at their ceilings); rows 16 and 17 (0.6 s each at most, estimated) have no design. So about 7 s stay open after every cut that holds or is same-bytes. Attention alone is 8.4 s of a 6-forward clip: 8.0 s needs fewer full-size forwards. The one arm that gets there, l4 (8.20 s), makes the background swim on two of three seeds and misses the picture lines: it does not ship. The SOL setting of row 3 (9.4-9.6 s on text) is the nearest other read; task #1736 judges its picture, and its first table reads over the allowance on the background.

## Order o690 (message id 5109): what sets the step, and the rows

The forward's time moves with the block sizes of the fused all-gather matmuls, picked from a swept table by tiles a core (models/tt_dit/models/transformers/minimax_h3/agmm_config.py:40-44, 296, 307-323). The table's fast "floor" entry is used only at rungs the pipeline lists: FLASH_TABLE_FLOOR_RUNGS = 77824 and 113664 (models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py:32). 77824, 77952, 78080, 78848 and 79872 all have 26 tiles a core; only 77824 is listed. LightX2V's pipeline lists no floor rung (pipeline_minimax_h3.py:2073-2075), so it has no step (2.55 against 2.58 s, task 1707).

T
echo "### Test (b): 78080 against as served (79872), anchor 77824 (77952 cannot be a rung: the tree takes only multiples of 256 rows, 8 devices x 32, transformer_minimax_h3.py:612)"; echo
pull $D/rungb/ROWS-rungb.md '^FORWARD \|^TWIN \|^VERDICT '
echo; echo "### Floor arm (rule R5): the table floor also at 78848, in the driver's process only, against as served"; echo
pull $D/floor/ROWS-floor.md '^FORWARD \|^TWIN \|^VERDICT \|^PAIR \|^  line [3-6]'
cat <<'T'

## What was tried by this task, with seconds and verdict

| lever | seconds a clip, arm against stock | verdict |
|---|---|---|
| l4: 4 forwards at 1/2, upscaler, 2 full | 8.20 against 14.96 | shelved: background 1.139 / 1.002 / 1.140 of stock, picture lines miss on 3 seeds |
| l3: 3 at 1/2, upscaler, 3 full | 10.11 against 15.04 | shelved: background 1.294 / 1.003 / 1.379 |
| l2: 2 at 1/2, upscaler, 4 full | 11.97 against 15.04 | shelved: background 0.889 / 1.361 / 1.083, flicker 3 seeds |
| m2: 2 at 2/3, upscaler, 4 full | 12.72 against 15.06 | shelved: background 0.902 / 1.621 / 1.028, flicker 3 seeds |
| padded to 78848, no table floor | 0.11 saved | rejected: no gain by the 0.3 s bar |
| o690 (a): served prompt 101 rows shorter | 0 | rejected: not possible, the rows hold no pad; not rendered |
| o690 (b): rung 77952 | - | rejected: not a possible rung |
| o690 (b): rung 78080 | 16.24 against 16.33 | rejected: the slow forward (2.418 s) |
| table floor at 78848 (side row of o690) | 15.28 against 16.32 | gain 1.04 s; the 79872 change is with code task #1738 |

## VBench of the low-res arms (rule line V: three-seed mean, imaging quality at most 0.004 and motion smoothness at most 0.001 under stock)

T
for a in l4 l3 l2 m2; do echo "- $a: $(pull $D/arms/$a/ROWS-$a.md '^- V VBENCH' | cut -c3-300)"; done
cat <<'T'

## What is left, and the next lever

- Left after row 13: about 7 s to 8.0 s on first+last (about 6.5 s on text). No same-bytes cut on record is over 0.7 s; all of them together are under 2 s.
- The next lever to try: low-res first again (the 3+3 or 2+4 shape), after a read of why its background misses. Why: only this class moves the clip by 3-7 s; everything else on record is under 2.1 s and missed, or same-bytes and under 0.7 s. Its background ratios are not ordered by the size of the cut: seed 42 holds at 1.00 on l4 and l3 but reads 1.36 on l2 and 1.62 on m2, while seeds 44 and 43 hold on l2 and m2 and miss on l4 and l3. That points at one step of the recipe (the upscaler's hand-over, the noise added before the full-size forwards) or at a different motion in the picture, not at the count of small forwards. First step, no device: the masks under arms/<arm>/bgviz and the clips on disk, per seed, to tell a swimming background from a different motion; then one arm with the hand-over changed. Estimated 3-5 s a clip if a 3+3 or 2+4 shape holds; not measured.
- After it, same bytes: softmax without its own max pass (row 16, up to 0.6 s) and the tile-row split (row 17, up to 0.68 s): both need a design first.
T
echo; echo "Written $(TZ=America/Los_Angeles date '+%H:%M PST %m-%d') by tt-project/t1713/ranked1713.sh."
} > $O.tmp && mv $O.tmp $O && echo "RANKED $O $(wc -l < $O) lines"
