# task 1554: the split of the VBench background score (continues task 1525, RULE-1509 verdict NOT DECIDED)

Run 5903 started 2026-12-08 19:52 EST.

## Rule (written before any split number)
- `tt-project/t1525/RULE-1554.txt` (beside RULE-1509.txt), written 19:58 EST 12-08.
- sha256 `3b6301e91e51a4f01e7b3a5ee307dd6818a2e6e5251ce6d9d81701ed373b0269`. Never rewritten after this line.
- RULE-1509.txt sha256 `71986e746150ff8fa5251a960c4a39cb92f5e75360a5a63e40b85597ef2b026e`, untouched; its verdict stays NOT DECIDED.

## Inputs
- Nine raw clips: `/home/smarton/fasth3/data/t1525/post-sc1/clips/flash{S,O,O2}-sc1s-n243-f6-t-s{43,44,45}-raw.mp4`
- Their scored rows (the gate's reference): `/home/smarton/fasth3/data/t1525/post-sc1/vb/*.log`
- Pairs, stills, TABLE.txt, PROPOSAL.md: `/home/smarton/fasth3/private/flash/background-text/`

## Log
- 19:58 EST 12-08: rule written and hashed. Scoring route reads usable on yyz2-c31u02 (`fasth3-score-bean up`).
  fasth3-score's `--py` has no route off blx04: the smallest change is next (harness repo, my lines only).
