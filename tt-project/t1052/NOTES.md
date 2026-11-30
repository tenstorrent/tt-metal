# t1052: the 12 cells of task #1045, reported in the form the daemon reads (no_push)

All times PST, 2026-11-30.

- 05:31 start. Task #1045 (run 3795) finished all 12 cells in blx04 job 608, but its hand-off gave `cells` as a
  list of rows; the daemon reads only a list of names or a dict name -> row (harness/runtime/ttp/cells.py), so it
  counted 0 of 12 and queued this task.
- 05:40 `verify_cells.py` (read-only, no device job, no clip rerun or re-measured) checks each cell on disk: control
  and arm clips exist, 243 frames and a full 242-pair series each, job 608's records show the arm's refine
  (3 forwards, 1344x768) starting from its control's own result (same rows hash), and the verdict recomputed from
  shimmer.jsonl by RULES.txt (sha256 615f861d..., unchanged) equals judge.json's. Result: 12 of 12 valid, the
  same numbers as #1045's table: 9 pass, 8+3 Euler misses in c4, c1 and alley. Rows: `cells.json`.
- Nothing reran, nothing lands. The result reached the user at 05:25 PST from #1045 (correction 05:27 PST); no
  second result note is sent.

## Next steps
None. Result folder: /home/smarton/fasth3/private/dense-parity-v1t/refine-same-res/ (REFINE.txt, index.html).
