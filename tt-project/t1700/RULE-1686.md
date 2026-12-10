# Task 1686 picture rule

Written 2026-12-09 22:53 EST, before any device job, render or read of a clip of this task. Never rewritten after a
clip is opened.

Sources (sha256 at the time of writing):
- task 1656's `PICTURE-RULE.txt` a2491448deff2739759ac48a66eac6f8f8c9ebd4e410a0afcc8886bf8c216df1, its numbers in
  `ALLOW-rule.json` (copied beside this file, cell `tx10`)
- `/home/smarton/fasth3/private/flash/RULE-add-1491.txt` ceb0ec479d947e783ce4200ea874fb00f6b90e41e0981625b4b9185d5f403be9
- `/home/smarton/fasth3/private/flash/RULE-add-1510.txt` d728b764edf0bc6e1d6bd782128ee79117527a6a60a29e6f7fcd8024b8fce746

## Cell and arms

Cell: HyperFlow Flash, 10 s text, 1344x768, 243 frames, 6 forwards: case `mos-n243-f6-t` (task 1656's `tx10`, the
clip its numbers were measured on). Seeds 44, 42 and 43.

An arm is read against stock from the same start noise (noise sha256 equal, else the pair is not a row), the same
tree, the same box and the same job. Stock = the attention multiplies as the tree runs them (HiFi2).

- `a-first`: LoFi attention multiplies on forward 1 only.
- `a-last`: LoFi attention multiplies on forward 6 only.
- `b-v-only`: LoFi on the attention x V multiply only, Q.K at HiFi2, on all six forwards.

## Verdict: per seed, never on a mean

An arm passes only when every line below passes on each of seeds 44, 42 and 43. A mean is printed beside the seeds
and decides nothing. A gap is taken in the worse direction (arm - stock for flicker, pulse, held frames, background,
swim and camera; stock - arm for luma and PCC). A gap equal to its number passes.

Per-seed numbers (task 1656's `seed_max` for tx10, the largest gap of the rounding-only pair of task 1634):

| line | tool | per seed at most |
|---|---|---|
| first pass: PCC frames (decides nothing alone) | steps1429 | 0.2202 |
| 1 FLICKER still area, own mask | flicker1634c | 1.4118 |
| 1 beside: flicker on stock's still area | flicker1634c | 1.6697 |
| 2 PULSE whole frame amp | pulse1634c | 0.159 |
| 3 HELD FRAMES % | cadence | 0 |
| 6 LUMA mean Y fall, frames 0 / 8 / 24 / 120 (hard, darkening is a defect) | dark | 0.1 / 0.3 / 0.8 / 4.0 grey |
| BACKGROUND ratio_own (hard, no allowance) | bgstab | ratio at most 1.10 |
| swim px a frame (own mask) | bgstab | 0.112 |
| camera px a frame | bgstab | 0.44 |

## The flicker row, as task 1491 measured it

Task 1491's method: the arm against dense from the same noise, every clip exported by one encode line from the
job's lossless frames (raw x264 veryfast crf 17, bframes=0, mbtree=0, the same line for stock and arm), the
difference video opened before a number is quoted, the arm's flicker against 1.03 x dense's, per seed shown.
Its windows (static_text, static_leaves) are fixed windows of the hedgehog start picture. The text clip has no
start picture, so the measure is its text form, flicker1634c: the same frame-to-frame luma change on the stillest
10% of pixels.

On each seed the flicker row passes when all three hold:
1. the gap on the own mask is at most 1.4118 and on stock's mask at most 1.6697 (the table above);
2. the by-eye read of the x8 difference video (frame minus previous, absolute, x8; stock left, arm right) does not
   call the arm busier than stock in areas that stand still;
3. where the arm's own-mask flicker is over 1.03 x stock's, the seed is named in the verdict, and it passes only
   when read 2 says `same` or `calmer` (the rounding-only pair of this cell itself reads 0.978, 1.255 and 1.040,
   so 1.03 alone cannot judge a seed of this clip).

Known limit, said with any verdict: this clip is a tracking shot (camera about 8 to 19 px a frame), so its still
area is small and its flicker numbers are coarse (3 to 10, against 0.17 on the hedgehog clip, where task 1491's
all-six arm read 0.304 against 0.166). A pass here is a pass for the text cell alone.

## The background row

RULE-add-1510's row is bgkept.py against the start picture; a text clip has none. Its text form is bgstab
`ratio_own` (the tool of `/home/smarton/fasth3/private/background-stability/TOOL`): at most 1.10 on each seed, with
swim and camera in the table. A clip that swims does not land (message id 1532).

## Order of looking (message id 2382)

For each seed: the colour pair (stock left, arm right) with the x8 difference video under each colour video, then
2x crops at frames 8, 24 and 120. The by-eye read is written per seed (`busier` / `same` / `calmer`, and `softer` /
`same` / `sharper`) before that pair's numbers are opened. A read and a number that disagree are a miss until a
second look explains it. Softening visible by eye fails the seed.

## What follows

- An arm that passes every line on 3 of 3 seeds goes to one timing A/B and, with a gain, lands for the Flash 10 s
  text cell alone, with an off value.
- An arm that misses a line on any seed does not land: its pairs and per-seed table go to
  `/home/smarton/fasth3/private/flash-cuts/` as a proposal.
- VBench only through fasth3-score, never on blx04; where its rows are not in when an arm is judged, that is said.
- Twin: stock seed 44 of the first job must match a twin of the same tree from another box byte for byte; where
  none exists that is said and each arm is compared with stock inside its job only.
