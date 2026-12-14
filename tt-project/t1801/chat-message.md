**Flash at the model card's 4-step grid: no 4-step arm holds the lines.** The fastest Flash arm that holds every line is still 6-step dense (13.89 s text, 14.80 s first + last). This is task #1801: 10 s 1344x768, seeds 42-44, one job per kind on yyz2-c21u08 (16:18-16:32 PST 12-13), each 4-step clip beside its 6-step twin from the same job and the same start noise. No code was needed: Flash on ltx-rt ([46dfa072d6a5](https://github.com/tenstorrent/tt-metal/commit/46dfa072d6a5)) already runs the card's grid (1.0, 0.682, 0.205, 0.036, 0) with `num_inference_steps=5`.

Seconds on the device per 10 s clip (median of 3) and what is left to 8.0 s:

| arm | text | first + last |
|---|---|---|
| 6 forwards, dense (the twin) | 13.89 (5.89 over) | 14.80 (6.80 over) |
| 6 forwards, T2's sparse forwards | 11.52 (3.52 over) | 12.75 (4.75 over) |
| 4 forwards, dense | 9.79 (1.79 over) | 10.51 (2.51 over) |
| 4 forwards, 2-3 sparse | 8.23 (0.23 over) | 9.13 (1.13 over) |
| 4 forwards, 2-4 sparse | 7.46 (0.54 under) | 8.47 (0.47 over) |

Both twins are inside 1 % of their records. TT Console LightX2V on record (task #1762): 20.3-20.7 s through its service on first + last.

Why each 4-step arm misses (rule committed before any clip; an arm holds only when every line holds on 3 of 3 seeds):
- **Text, flicker on still areas** (cafe scene, still camera, the clip's own still area, crf 23 encode; bar 1.2 x the twin). Grey levels a frame at seeds 42 / 43 / 44: 6 dense 0.019 / 0.011 / 0.018; 4 dense 0.031 / 0.023 / 0.034 (1.61 / 2.03 / 1.91 x 6 dense); 4 with 2-3 sparse 0.074 / 0.059 / 0.095 (2.38 / 2.61 / 2.77 x 4 dense, 3.8-5.3 x 6 dense); 4 with 2-4 sparse 0.225 / 0.174 / 0.256 (7.26 / 7.71 / 7.50 x 4 dense, 11.7-15.7 x 6 dense). The dense 4-step arm misses on 3 of 3, so the 4-step grid itself carries the miss, before any sparse forward.
- **Text, background:** 4 dense holds on 2 of 3 seeds, 2-3 sparse on 1 of 3, 2-4 sparse on 0 of 3 (1.5-2.2 x the twin).
- **First + last** (hedgehog pictures; regions sign text / leaves): 4 dense is 0.7-1.1 grey levels darker than the twin on seeds 42 and 44 (raw clips; the serving host corrects luma for users) and flickers more on those two (seed 42: 1.31 x / 2.37 x). 4 with 2-3 sparse misses flicker on 3 of 3 (sign text 1.34-1.48 x the twin). 4 with 2-4 sparse misses flicker (6-10 x its dense twin) and background (1.2-1.4 x) on 3 of 3.
<<VBENCH>>
- **The look** at frames 8, 60, 120, 180, 240, twin beside arm: 24 of 24 ok (no smear, pasted panel or seams); the 4-step sparse text clips are softer. Audio holds on 30 of 30.

The 6-step T2 arm, read the same way: on text its flicker is 1.80 / 2.21 / 1.91 x the dense twin (0.035 / 0.025 / 0.034 grey levels). That agrees with the serving project's check on f302 (up 1.5-1.9 x). On first + last it holds background and brightness on 3 of 3 and flicker on 2 of 3 (leaves 1.36 x on seed 42).

Beside Console LightX2V on record: text flicker 0.037 / 0.028 (seeds 42 / 43); 6 T2 and 4 dense are at or under it, both sparse 4-step arms above it. First + last 0.146-0.183 (sign text) and 0.139-0.168 (leaves); only 4 with 2-4 sparse (0.56-0.66) is above it.

For the 8.0 s target: the only arm under 8.0 s (7.46 s, text) flickers 12-16 x the twin. On text a dense forward costs 2.04 s, a sparse one 1.26 s, the video decode 1.40 s and set-up 0.15 s; forwards plus stages add up to each clip within 0.004-0.020 s. So 4 dense forwards alone are 8.16 s: under 8.0 s needs sparse forwards that hold flicker, or a cheaper forward.

Keys for a per-job try (nothing changes for users; the step count and sparse forwards users get stay your call after the serving project's one-box proof): `num_inference_steps=5`, with `H3_SOL_DENSE_JOB=1` or `H3_SOL_SPARSE_STEPS_JOB=2-3` / `2-4`. The serving project has them with the rows (note f02c611776a61082).

Table: /home/smarton/fasth3/data/flash-4step/rows/rows.txt (blx04). Pairs, difference pages, sheets and full-size cuts: /home/smarton/fasth3/private/flash-4step/.
