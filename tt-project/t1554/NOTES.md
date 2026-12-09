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

## 20:15-20:32 EST 12-08: one row scored, the route went off, the look done

- Harness fix committed (harness repo 4d71c480, plain git): the `--py` script travels as `list-script.py`.
- Relaunch `split1554b` (20:15 EST): 1 of 9 scored, then exit 75: at about 20:17 EST another tenant's device
  test (a pytest with a chip open, pid 915578) started on yyz2-c31u02 and the scorer left (its guest rule).
  `fasth3-score-bean up` exits 75 while that lasts. Not worked around.
- Row 1 (gate passes): S seed 43: PRE 0.9786, FIR 0.6838, mean 0.83122 against the scored 0.8312.
- Now running: detach `split1554c` (run folder 5903), the same fasth3-score call with
  `--retry 40 --retry-rc 75 --retry-delay 180`: it resumes (scored clips are skipped) when the host is free.
  retry_when: `ttp detach --check tt-project/state/runs/5903/split1554c.rc`.
- Coordinator 20:15 EST: blx04 submits are paused from 20:12 EST. On a frame-to-frame gap the keys-back note
  and the `BACKGROUND:` line go out at once; the one blx04 job waits on `fasth3-blx04-users-first` exiting 0.
- The look (a subagent read all 20 pair stills, frames 120-123 and 200-203 of each of the six pair videos,
  and the six swim maps; frames in /home/smarton/fasth3/data/t1554/look/):
  s43, s44, s45: no swim seen in S beyond O/O2. S is a different picture from O on every seed (graffiti,
  posters, pan offset), and O2 differs from O by about as much. Seed 44: the grille above the door is
  brighter in the difference panel under S than under O, and as bright under O2. Seed 45: S is busier only on
  its yellow brick (top band, window arch); O2 has the same arch and is as busy there. Not judged: slow wobble
  over seconds (stills and 4-frame runs cannot show it; the x8 panels saturate on brick edges under the pan).
- Next (on wake): `python3 tt-project/t1554/read1554.py` (gate, then the reading); `FIRST:` rows by ttp note;
  the `BACKGROUND:` line; the second note to sulphur (keys stay dropped, or keys back at once);
  TABLE.txt (both copies) and PROPOSAL.md; check note 1 (492163c2585f9f74) was filed; obligation receipt;
  result.json with cells sulphur-now, term-split, sulphur-note.

## 20:49-20:51 EST 12-08: after the blx04 reboot (booted 20:43 EST), run 5925 (light wake)

- The reboot cut `split1554c` short on its 6th try (every try exit 75: the other tenant's device test, pid 915578,
  still has a chip open on yyz2-c31u02; `fasth3-score-bean up` exits 75 at 20:49 EST). Still 1 of 9 scored
  (S seed 43); no other split number exists; RULE-1554.txt unchanged.
- Relaunched 20:49 EST as detach `split1554d` (run folder 5925), the same call, `--resumable --retry 40
  --retry-rc 75 --retry-delay 180`. retry_when:
  `ttp detach --check tt-project/state/runs/5925/split1554d.rc`.
- Note 1 to sulphur (492163c2585f9f74) is still queued behind the hourly limit (`ttp note --status`).
- Next (on wake, standard tier): as listed above (read1554.py with the gate first, `FIRST:` rows, the look
  beside the numbers, `BACKGROUND:` line, second note to sulphur, TABLE.txt and PROPOSAL.md, receipt, result.json).

## 21:19-21:30 EST 12-08, run 5944: the split is read; reading DIFFERENT PICTURE, NOT SWIM on every seed

- `split1554d` ended rc 0 at 21:18 EST: all nine clips scored on yyz2-c31u02 through fasth3-score. Logs:
  `/home/smarton/fasth3/data/t1554/split/flash{S,O,O2}-s{43,44,45}.log`.
- `read1554.py` fix: fasth3-score's final `VB` line has no `frames`; it is on the `part VB` line. `vb()` now merges both.
- Gate: all nine inside 0.0005 (diff 0.00000, 243 frames each). Output: `/home/smarton/fasth3/data/t1554/READ-1554.txt`.
- Rows (dS = S - O, d2 = O2 - O):
  s43 PRE +0.0048 / -0.0002 no gap; FIR -0.1141 / -0.0356 GAP
  s44 PRE -0.0030 / -0.0043 no gap; FIR -0.0543 / +0.0348 GAP
  s45 PRE -0.0015 / +0.0001 no gap; FIR -0.0805 / -0.0168 GAP
  Each seed and over the seeds: DIFFERENT PICTURE, NOT SWIM (no). RULE-1554.txt unchanged (sha256 3b6301e9...).
- Checks beside the numbers: frame-by-frame curves (`CURVE-1554.txt`: S's FIR starts level with dense, the gap
  opens from about frame 120; no S-only PRE step) and `drift1554.py` (`DRIFT-1554.txt`: luma, contrast, saturation
  and detail from frame 0 to 242 run the same in the three arms). Sheets of frames 0, 120, 242:
  `/home/smarton/fasth3/data/t1554/drift/sheet-s{43,44,45}.jpg`. Looked at all three: wall sharp and rigid in each
  arm; seeds 43 and 45 show other content in S than in O; at seed 44 the arms look nearly alike, so the stills do
  not show what lowers S's FIR there (the smallest gap, -0.054).
- No real miss: no blx04 device job (step 3), no keys-back note.
- Notes: `FIRST:` 21:20 EST, `BACKGROUND:` 21:21 EST; note 1 to sulphur delivered (492163c2585f9f74); note 2
  (`sulphur-note-2.txt`, keys stay dropped, with the rows) queued behind the hourly limit as 56b299425238cc1b.
- TABLE.txt section 7 added (both copies, identical); PROPOSAL.md updated; stills and `SPLIT-1554.txt` copied to
  `/home/smarton/fasth3/private/flash/background-text/`.
- Next: nothing left here. RULE-1509's verdict stays NOT DECIDED as written.
