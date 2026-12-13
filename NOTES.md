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

## 23:02 PST 12-12 (after the 5th compaction): step 3 design, nothing staged yet
- Box: yyz2-d35u02 (lock `yyz2-d35u02`, folder /mnt/raid/smarton/fasth3-d35u02). It has tree-a03c58046a92 (the parent)
  and build-7521c0d87053 (the exact head's build key). yyz2-c21u08 has no build for the head.
- Twin (lanes' record, tree a03c58046a92, clip ex4s-n243-f6-e-s44): latent 4f8fb198efee2097, frames 1130b80fcce284ad,
  sound e72f3fe53ece761c.
- Files to write under /home/smarton/fasth3/tt-metal/tt-project/t1738/ (tp-commit them):
  drive_flash1738.py = t1713/drive_flash1713.py + a `:B` flag in T1713_PAD (base arm: the modules' table-floor rows minus
  79872/8 = 9984, switched only on a warm-up clip, traces released); job1738.sh = t1731/job1731.sh with the driver path
  in/t1738/drive_flash1738.py; stage1738.sh (git archive of d37a0b01287f -> tree-d37a0b01287f, rsync --link-dest against
  tree-a03c58046a92; driver, job script, tasks/t1738-pair.env); chain1738.sh from t1713/chain1713r.sh (gate1731.sh,
  occupancy, ttp lock --timeout 600 yyz2-d35u02, twin check, box-hours); finish (rows, reconcile, gap, judge1713w.py).
- tasks env: T1588_TREE=tree-d37a0b01287f, T1713_DENSE=2048, T1713_PAD=n:0:L,b:0:L:B,c:0:B
- Plan: wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,wnex4s-n243-f6-e-s44,nex4s-n243-f6-e-s44,nex4s-n243-f6-e-s42,
  nex4s-n243-f6-e-s43,wbex4s-n243-f6-e-s44,bex4s-n243-f6-e-s44,bex4s-n243-f6-e-s42,bex4s-n243-f6-e-s43,
  wcex4s-n243-f6-e-s44,cex4s-n243-f6-e-s44 (n = head, b = base, c = short prompt in the base arm; plain = twin).
- 1713's floor job (8 clips) took 209 s on c21u08: 12 clips fit one 570 s body.
- Results go to /home/smarton/fasth3/data/flash-floor-79872/, the sheet to /home/smarton/fasth3/private/flash-floor-79872/.
- Next: write the files, stage, ledger entry, launch the chain detached, hand off waiting if it outlasts the run.

## 23:14 PST 12-12: coordinator update of 23:05 PST (wins over the spec), state after 7 compactions

Update's points: (1) pair goes to yyz2-c21u08 (d35u02 lock held by 1736/1725), never both boxes; (2) shapes: no shape
takes the fast entry at 79872 without its own picture rows: guard needed; (3) other kinds: name which served Flash
kinds pack to 77825-79872 and are not first+last; add one start-picture clip (served-length prompt, seed 44) on base
and head to the pair job; (4) tree-own ladder 82688 -> 79872 is fine, say it in the landing note; (5) reply on sulphur's
note 624a6cec1f04faea before the pair ends; (6) landing: >= 0.3 s on every seed, picture lines on every seed, (a), (b).

Done since: `scratch/kinds_check.py`: the ONLY t2va cells whose packed length can be 77825..79872 with 1..3008 prompt
tokens are 10 s first+last at 1344x768, 1536x672 and 768x1344 (75402 rows without prompt, prompt 2423..3008 tokens).
No text or start-picture clip reaches it (10 s start picture: at most 74378 rows). So (a) names no other kind.
(b): 768x1344 and 1536x672 first+last with long prompts pad to 79872 and would read the floor on the head.
Existing guard FLASH_NO_FLOOR_RUNGS (pipeline_minimax_h3_flash.py:37) covers only (1344, 768): 77824.
Extending it moves those two shapes to 81920 on serving's ladder (not warmed there). A per-request floor switch
(like set_balanced_rows_pins: transformer :1006, trace key :712, pipeline :4827, warm state :4881) keeps length and
bytes but is likely over 20 lines.

Not committed in root yet: tt-project/t1738/drive_flash1738.py, chain1738.sh (chain written for d35u02; for c21u08:
BOX/T, `ttp occupancy` in place of gate1731.sh, box's bin/job1713.sh conventions).
Nothing staged on a box, no ledger entry, no lock, no device job yet. Reply to sulphur not yet sent.

Next: guard decision + commit (test fails on base), reply to sulphur, check c21u08 for build key 7521c0d87053,
stage, launch chain detached, hand off waiting on its .rc.
