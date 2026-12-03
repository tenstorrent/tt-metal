# Task #1220 notes (state at 03:19 PST 2026-12-03, run 4455)

CPU only: nothing rendered, nothing submitted to blx04, no tree change.

## Done
- Task #1205's 21 kept chain clips re-measured on the report's scale (`fold1220.py`, 34 s through `fasth3-cpu`):
  `/home/smarton/fasth3/private/lx-chain-runaway/t1205/chatscale.txt`, `rows.json`, `flick.txt`.
  Its own scale reads 1.16-1.20 times higher (lossless frame, other luma and resize); the verdicts agree.
- REPORT.md rewritten: P, both T tables, the RULE.txt clause table, flicker rows (level 0.85, bands, HyperFlow, task #1205's
  arms), the six pairs (all play). Task #1215's report is kept as REPORT-1215-0305.md. STATE.txt rewritten.
- Looked at: sheets/t1205-soften-4.jpg, sheets/t1205-strength-3.jpg, sheets/join-level085.jpg, sheets/pairs-frames.jpg.

## Pick as it stands
Level the fed-back frame to 0.85 of the first picture's detail (t1215/level.py, sigma 3). Holds by the coordinator's rule;
by RULE.txt it misses (f) only (softer first frame at each join, 2.40-3.04 against 2.01). Softened start frame: not level
(still rises each step). Lower strength: worse. 8 forwards, shifts, level on blx04: no clip yet.

## Next step (when `probe1220.sh 29 1796300100` passes: task #1205 has 29 clips or more and no job running, or 04:15 PST)
1. `tt-project/harness/bin/fasth3-cpu /home/smarton/sulphur/ltx-server/.venv/bin/python3 -I tt-project/t1220/fold1220.py > /home/smarton/fasth3/private/lx-chain-runaway/t1205/chatscale.txt`
2. `t1215/flick.py` on the new arm folders under `t1205/` (lev085, lev10, d, e9, e3, clips 5-8), and `t1215/stat8.py` and
   `flick.py` on `/home/smarton/fasth3/private/hyperflow-chain8/clips` (task #1216), when it holds clips.
3. Stills of each new arm's first and last clip (`t1215/sheet.py`; a label must not contain "=").
4. Rows into REPORT.md's P and T; rewrite STATE.txt; `ttp note`; `ttp obligation progress o469`.
5. Settle: does level 0.85 repeat on blx04's lossless frames (level by the rule, not soft)? Does 8 forwards or a shift hold level?
