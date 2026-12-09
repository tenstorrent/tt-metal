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
