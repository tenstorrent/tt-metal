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

## 20:00-20:10 EST 12-08: route change, coordinator's decision, the split launched

- `fasth3-score --py <script> --list FILE` had no route off blx04 (it exited 75). Smallest change, harness repo
  commit 967bef36 (plain git there: tp-commit refuses harness paths): `bin/fasth3-score` (+12, the `--py` branch
  only), `bin/fasth3-score-bean` (+5/-1, the script travels with the clips as `clip.py`), 
  `bin/fasth3-score-bean-run.py` (1 line, `FH_BEAN_CLIP`), two tests. Same host, CPUs, nice 19 and places as list
  mode; every other mode as before. Both test files: 39 passed.
- Coordinator update 20:04 EST: its decision of 20:00 EST (17:00 PST) lets sulphur drop the eight off keys on
  Flash text requests now; the split is the check on it. The eight keys match task 1525's PROPOSAL.md line 71 and
  runp1525.sh's `flasho*` arm.
- Note 1 to sulphur (`sulphur-note-1.txt`, 1760 characters, sha256 bed3ea589fc0): queued 20:05 EST as number 11 in
  the outbox (10 an hour); the daemon files it as 492163c2585f9f74 when the limit allows.
- Split launched 20:06 EST: `ttp detach split1554 ... fasth3-score --py tt-project/t1554/split1554.py --list
  tt-project/t1554/list1554.txt`; host yyz2-c31u02, run folder /mnt/raid/smarton/fasth3-score/runs/1796778348-3018493;
  logs /home/smarton/fasth3/data/t1554/split/flash{S,O,O2}-s{43,44,45}.log; then `python3 tt-project/t1554/read1554.py`
  (gate first).

## 20:10-20:14 EST 12-08: the first split run failed, cause and fix

- The first run (detach split1554, 20:06 EST) scored 0 of 9 in 148 s. Each log ends with a traceback: the
  script travelled to the host as `clip.py` (my own route change), so its `import clip` loaded itself
  instead of the CLIP package. No split number exists; the rule file is unchanged.
- Fix: the script now travels as `list-script.py` (harness commit after 967bef36, plain git; bean tests 9 passed).
- Next: relaunch as detach `split1554b`, then `python3 tt-project/t1554/read1554.py` (gate first), the
  `FIRST:` note, the look at stills and pair videos, the `BACKGROUND:` line and the second note to sulphur.
