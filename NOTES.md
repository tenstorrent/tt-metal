# t1738 notes (Flash first+last floor rung 79872)

## Done
- Step 1: FIRST note sent. 79872 = 9984 rows a device = 26 tiles a core, same floor blockings as 77824; no chunk or pin switch.
- Step 2: code + test commit d37a0b01287f (parent a03c58046a92 = origin/ltx-rt). Build key of head: 7521c0d87053.
  Tests (2 files): head 52 passed, 1 skipped; base pipeline file + new tests: 3 failed, 49 passed
  (rungs0 floor test, added0 ladder test, 768x1344-10s portrait test). Commit made with
  SKIP=check-models-do-not-import-tests (pre-existing fault in models/tt_dit/tools/diffvae_bench.py:756, an LTX file).
- scratch/ladder_check.py: on serving's ladder (rung every 2048) all 10 s first+last cells stay at 79872 and now read
  the floor (16:9, 21:9, 9:16); non-first+last requests of 77825..79872 rows move 79872 -> 81920; text short stays 73728.
  Portrait 768x1344 10 s first+last now reads the floor at 79872 (unmeasured; c1c2bd5c8ad3 repaint was at 77824).

## Box
- 22:57 PST: yyz2-c21u08 lock held by another project's task; yyz2-d35u02 free -> use yyz2-d35u02
  (folder /mnt/raid/smarton/fasth3-d35u02, has tree-a03c58046a92 and build 7521c0d87053 = head's build key).
- Twin for first-clip byte check: the lane's own record at trees with a3bcb6465a02 (see tt-project/t1731/tiptwin1731.sh),
  NOT the blx04 record 9e4ba95f7a2ecf18 / 0b9816e082610250.

## Next step
1. tt-project/t1738/: driver = copy of t1713/drive_flash1713.py + base arm flag (removes 9984 from modules'
   agmm_table_floor_rows on the arm's warm-up clip), stage of tree-d37a0b01287f with --link-dest, job script, chain.
2. Landscape pair job (warm + seeds 44, 42, 43 per arm, served-length prompt at 79872; short-prompt seed 44 at 77824
   both arms), then portrait pair job. Rows -> /home/smarton/fasth3/data/flash-floor-79872/.
3. Picture lines (t1713/judge1713w.py), VBench via fasth3-score --list, sheet in /home/smarton/fasth3/private/flash-floor-79872/.
4. Land (land branch with only d37a0b01287f, ponytail, slop, checks, ttp push --detach) or miss table.
- Pending: obligation o690 progress/receipt; landing note to sulphur as reply on note 624a6cec1f04faea.
