# t1658 notes (run 6333, 2026-12-09 EST)
- port1658.py ports the stop path of commit 610bb9728a6a into a body (1597, 1591, 1612, 1637, 1526d); driver.diff is the
  driver diff of that commit (t1593/drive_flash1593.py); it applies with `patch <driver> < driver.diff`.
- t1649/dry1649.sh takes 1597, 1591, 1612, 1637 too (DRY_BODY=<file> checks a candidate file).
- Candidates: /tmp/t1658/out (bodies and drivers). Quick case C passed on all four (run 6317).
- 11:20 EST: full dry cases run detached as dry1658 (dryall.sh; log and rc in run folder 6333).
- Run 6317 (ended with no hand-off) changed nothing outside /tmp/t1658 and this folder: its last command (the move into
  the task folders) never ran; no file on a lane or on f201 was written.
Next: on DRYALL rc 0 move the candidates into t1597, t1591, t1612, t1637, t1526 and commit; f201's staged pair;
open chains (OLDBODY notes); PORT-STOPPATH.md; the lanes' first log with `T1205 gate`.

## 11:25 EST 12-09 (run 6333): state at the hand-off
- f201 pair in git with the stop path: commit 0dd3a8c08700 (dry 7 of 7). Not restaged on f201: gate BUSY (another owner's task holds it).
- Dry cases of 1591 (7 of 7 passed), 1612, 1637, then lane body 1593: detached dry1658, log state/runs/6333/dry1658.log.
- Landing of 1591, 1612, 1637, 1526d: detached land1658c (land1658.sh --wait), log state/runs/6333/land1658c.log, ends `LANDALL rc 0`.
- The wait: probe = land done, then `wait1658.sh f201`; step `pass1658.sh f201` (restage under the f201 lock); then probe `wait1658.sh lanes`,
  step `pass1658.sh lanes` (reads each lane's first ended log with the gate line; all lines there: final hand-off from handoff-final.json).
- OLDBODY notes posted: 1633, 1652, 1653, 1654, 1656. Recipe: PORT-STOPPATH.md.
- Next step by hand if a wake comes: read the step's output tail; see result.json's next_step.
