# Task 1693: the rule, written 2026-12-10 03:43 EST, before any job and before any clip of this task exists

Cell: Flash 10 s text 1344x768, 243 frames, 6 forwards (`mos-n243-f6-t`), seeds 44, 42, 43.
Tree: ltx-rt d9649bb06011aba0e8272a4565e38fc8c6602122, one tree for every clip, all clips on one day.

## The picture rule

Task 1686's rule, unchanged: the file `RULE-1686.md` beside this one (sha256
2f3b10f2c727c54edcc13b0e57e660c6c4f28dfcfbe230b5940e61c01ea0986f, the same bytes as
/home/smarton/fasth3/private/flash-cuts/t1686/RULE.md) with its allowance table `ALLOW-rule.json` (sha256
a64a45120a91c8c6223a45fdaeba914ff5858e176d927f4f7e2518df18cbca35). Where it says task 1686, read task 1693; where it
names its arms, read the arms below. Nothing in it is loosened or tightened here.

Every arm is read against stock (arm A) from the same start noise, same tree, same box, and judged per seed on
44, 42 and 43, never on a mean. A seed passes the picture rule when every line of RULE-1686.md holds for that seed.
The by-eye read of each pair (busier / same / calmer, softer / same / sharper) is written by a reader who has not
seen the numbers, before the numbers are opened.

## The VBench line (added for this task, per seed)

Scored only through fasth3-score on a Beanfield CPU host. A seed where imaging quality is more than 0.004 lower than
stock, or motion smoothness more than 0.001 lower than stock, is reported as a miss of the VBench line. A difference
exactly at the limit is not a miss. The other dimensions are given as rows without a line.

## The speed line (added for this task)

At least 0.15 s a clip saved against stock, on steady clips of one job on yyz2-d30u08 (each process's first clip left
out, the first clip after a key change inside a process left out, the slow second clip of seed 44 left out), with the
1-minute host load beside each block. An arm that saves less misses the speed line.

## Arms

- A stock: no key (the request task 1686's stock clips were made with; they must come out byte for byte).
- B first forward at two-thirds size: MINIMAX_H3_LOWRES_STEPS=1 MINIMAX_H3_LOWRES_SCALE=2/3.
- C LoFi attention multiplies: MINIMAX_H3_SDPA_LOFI_FORWARDS=5,6 if that arm passes the picture rule on 3 of 3 seeds in
  job 1, else MINIMAX_H3_SDPA_LOFI_FORWARDS=6 (the arm task 1686 passed). No other LoFi arm is tried.
- D: B and C together.

## Step 3 verdict (forwards 5 and 6 against stock)

Pass: the picture rule holds on 3 of 3 seeds. A miss on any seed is reported with playable pairs (stock left, arm
right) and its rows; it changes arm C to forward 6 alone and nothing else. The VBench line is judged apart and
reported per seed beside it.

## Rows given beside the lines (no new line, reported for stock and each arm alike)

- Background stability: a row for B, C and D against stock on the same seeds from the tool in
  /home/smarton/fasth3/private/background-stability/ (the measure RULE-1686.md's BACKGROUND line already uses:
  ratio_own at most 1.10, swim and camera inside its table). A cell that swims does not land.
- Audio: its own quality per clip (loudness, clipping, noise), for stock and each arm alike, not similarity to stock.
- Seconds: blocks of the arms alternated in the job; a block whose dense forwards differ by more than 10 ms from
  stock's is named.

Nothing lands from this task and no default changes: a miss of any line written here goes to the user as a proposal
with the pairs and the per-seed table.
