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

## 23:25 PST 12-12: state at hand-off of run 6811 (8 compactions; nothing staged, no device job ran)

Done: steps 1-2 (commit d37a0b01287f; CPU tests 52 passed, 1 skipped; on base 3 fail). Kinds check (scratch/kinds_check.py).
Driver and chain in the project root: tt-project/t1738/drive_flash1738.py, chain1738.sh (root commit e6e63368e793).

Box: yyz2-c21u08 has builds a29b7b89691c, ee42344e8464, f1d42f712847 only. The head's build key is 7521c0d87053
(C++ differs from f1d42f712847: cq_dispatch_subordinate.cpp, ring_joint_sdpa_*; a 2.7 G build cannot be copied, limit
about 200 MB). So the pair cannot run there on the exact head; it goes to yyz2-d35u02 (build-7521c0d87053 and
tree-a03c58046a92 are there). chain1738.sh is written for yyz2-d35u02.

Driver: mode letter in the clip name: t text, a start picture only, e start + last. Canvas fixed at 1344x768
(REQUEST, line 175), so portrait and 1536x672 rows cannot be rendered with it (the update's option 3 is out).

Pair plan (16 clips, about 380 s with load, body 570 s), tasks/t1738-pair.env on the box:
  T1588_TREE=tree-<head sha12>   T1713_DENSE=2048   T1713_PAD=n:0:L,b:0:L:B,c:0:B
  head arm: wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,wnex4s-n243-f6-e-s44,nex4s-n243-f6-e-s44,nex4s-n243-f6-e-s42,
            nex4s-n243-f6-e-s43,wnex4s-n243-f6-a-s44,nex4s-n243-f6-a-s44
  base arm: wbex4s-n243-f6-e-s44,bex4s-n243-f6-e-s44,bex4s-n243-f6-e-s42,bex4s-n243-f6-e-s43,wcex4s-n243-f6-e-s44,
            cex4s-n243-f6-e-s44,wbex4s-n243-f6-a-s44,bex4s-n243-f6-a-s44
  (plain token = short prompt at 77824, the twin: latent 4f8fb198efee2097, frames 1130b80fcce284ad; n = served-length
  prompt on the head; b = the same with rows 9984 taken off the floor (the parent commit's table); c = short prompt
  on the base arm; -a- = start picture with the served-length prompt, 73893 rows -> 75776, must be equal by bytes.)
Still to stage on yyz2-d35u02: tree-<sha12> with --link-dest against tree-a03c58046a92 (COMMIT file with the full sha),
bin/job1738.sh (= t1731/job1731.sh with the driver path in/t1738/drive_flash1738.py), in/t1738/drive_flash1738.py,
tasks/t1738-pair.env; a ledger entry (ttp machines change add); ttp occupancy yyz2-d35u02 --step test; then
  ttp detach chain1738 --idle-ok "waits on the yyz2-d35u02 lock" -- env T1738_KEY=pair T1738_PLAN=<plan> \
    /home/smarton/fasth3/tt-metal/tt-project/t1738/chain1738.sh

Side effect (a), other kinds: settled from the packing code. Only 10 s first+last at 1344x768, 1536x672 and 768x1344
(75402 rows without the prompt, prompts of 2423..3008 tokens) pack to 77825..79872. No text or start-picture clip does
(10 s start picture: at most 74378 rows). Nothing moves to 81920. The Flash tables are keyed ("t2va", 4, 8) only, so a
ref2va pipeline has no floor rung.

Side effect (b), shapes: NOT built. With d37a0b01287f alone, 1536x672 and 768x1344 first+last clips with prompts of
2423+ tokens also read the fast table at 79872, without picture rows of their own.
  Guard A (FLASH_NO_FLOOR_RUNGS gets 79872 for (1344, 768) and (672, 1536)): 2 lines, but on serving's ladder those
    canvases then pad to 81920, a length serving does not warm (portrait: every 10 s first+last clip, since 77824 is
    skipped already). Needs a change on serving's side: not the preferred outcome.
  Guard B (preferred: the other canvases keep 79872 and their bytes): reuse the per-request rows_pins trace variant.
    Pipeline: a table FLASH_FLOOR_ONE_CANVAS_RUNGS = {("t2va", 4, 8): (79872,)}; _balanced_pins_at and
    _table_key_request also cover its rows (off on a canvas other than FLASH_BALANCED_CANVAS).
    Modules: agmm_kwargs drops the floor when rows_pins is off, but ONLY at rows that are not balanced rows.
    CAVEAT: `floor = rows in table_floor_rows and (rows_pins or rows in (pins or ()))` is NOT safe: to_out
    (attn._out_pins) has no 9728 key and reads the table with its floor at 9728 with the gate off today (1536x672 at
    77824); that form would change those bytes. The modules must know the balanced rows (store agmm_balanced_rows on
    block and attention, pass it to agmm_kwargs), about 16-20 added lines in all: at the edge of the update's bound.
    Cost: warm-up runs a second trace at 79872 (on 1536x672, through _table_key_request): one more forced-fit run and
    trace at load on serving; DRAM and load time of it are not measured. Tell sulphur and the coordinator.
  If guard B does not fit the bound: no push, one ROWS note with the numbers, the coordinator decides.

Not sent at 23:25 PST: nothing staged, no ledger entry, no lock taken, no device job.
Next step: build guard B with a test line that fails on base (or decide no push), CPU tests, stage, run the pair.

## Run 6823 (23:26 PST 12-12 on), state at 23:45 PST

Done in this run:
- Shapes guard built and committed: d3f6da7383c2 on the task branch (18 added source lines: transformer +5/-1,
  Flash pipeline +13/-4, test +3/-1). At 79872 only 1344x768 reads the table floor; 1536x672 and 768x1344 read the
  table without it (the parent's programs, under the off trace-key variant: one more program set at load and one
  more trace at 79872 on the first such request). 77824 unchanged on every canvas.
- CPU tests: 75 passed (test_flash_minimax_h3.py + test_trace_release_minimax_h3.py, build 7521c0d87053 on blx04,
  log state/runs/6823/out/clip-1.log). Fails on base: `AssertionError: the floor's gate` with both files reverted.
- Land branch `ttp/t1738-land` = d038639c71d621c43fb72d5707db1691d8188e0e (parent d37a0b01287f, on origin/ltx-rt
  a03c58046a92; code commits only; 35 added lines against origin/ltx-rt). This is the exact head for pair and push.
- Pair driver and chain in the root: commit ef2a6ba4558b (tt-project/t1738/drive_flash1738.py, chain1738.sh):
  base arm through the transformer's `_floor_rows` and the parent's gate, portrait flag P, row fields
  `floor_rows_run`, `rows_pins_run`.
- Coordinator's update of 23:36 PST: box is yyz2-d30u08 (behind task 1725's pair), not yyz2-d35u02 unless d30u08
  cannot take the pair by about 00:30 PST. Side effect (a) settled by the read. Order o700 (user msg 5137) is
  another task's Flash work: nothing changed for it but the box.

Box finding (23:45 PST): yyz2-d30u08 has no build-7521c0d87053 (builds there: a29b7b89691c, d376121a6dc3,
f1d42f712847; none holds the dispatch commit 7521c0d87053). Task 1725 runs the tip's tree there on
build-a29b7b89691c (t1725/job1725.sh line 5). t1725/tree-a03c58046a92 is on the box (link-dest for my tree).
No tree build on that box's host CPUs is allowed.

Pair plan (one job, 570 s body):
- tasks/t1738-pair.env: T1588_TREE=tree-d038639c71d6, T1713_DENSE=2048, T1713_PAD=n:0:L,b:0:L:B,c:0:B,q:0:L:P,r:0:L:P:B
- PLAN: wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,wnex4s-n243-f6-e-s44,nex4s-n243-f6-e-s44,nex4s-n243-f6-e-s42,
  nex4s-n243-f6-e-s43,wbex4s-n243-f6-e-s44,bex4s-n243-f6-e-s44,bex4s-n243-f6-e-s42,bex4s-n243-f6-e-s43,
  wcex4s-n243-f6-e-s44,cex4s-n243-f6-e-s44,wqex4s-n243-f6-e-s44,qex4s-n243-f6-e-s44,wrex4s-n243-f6-e-s44,
  rex4s-n243-f6-e-s44 (plain = short prompt 77824 = the twin; n head, b base, c short prompt on base = plain by
  bytes; q/r portrait head/base = equal by bytes).
- Twin: lanes' record of ex4s-n243-f6-e-s44: latent 4f8fb198efee2097, frames 1130b80fcce284ad, sound e72f3fe53ece761c.

Next step: stage tree-d038639c71d6 (git archive of ttp/t1738-land, --link-dest t1725/tree-a03c58046a92), job1738.sh,
driver and env on the box; ledger entry; line to Quad on note 266f2784e7e61db4; launch the chain detached; then
steps 4-5 of the spec.

## Run 6823, state at 23:52 PST 12-12 (after compaction 4)

- Build on yyz2-d30u08: no build-7521c0d87053 there (the head's key). The pair runs on build-a29b7b89691c, as task 1725's
  job does for the tip's tree: one dispatch kernel fix behind (only `cq_dispatch_subordinate.cpp` differs in build inputs).
  Both arms run on that same build in one job; the twin by bytes is the gate. Say this in rows and notes.
- Root scripts (tt-project/t1738/): `job1738.sh` (the box's bin/job1713.sh with the 1738 driver), `chain1738.sh`
  (BOX=yyz2-d30u08, lock, pulls, twin check, box-hours), `stage1738.sh <commit>` (git archive of the land head into
  /home/smarton/fasth3/data/flash-floor-79872/stage, rsync -c with --link-dest t1725/tree-a03c58046a92).
- Staging: first try sent the whole tree (wrong link-dest form, cut at 2 min, about 110 MB crossed the copy queue);
  the partial tree was removed, the script fixed (trailing-slash form, base tree's times on every file), and started
  again detached: log `tt-project/state/runs/6823/stage1738.log`, rc `.../stage1738.rc`.
- Land head: ttp/t1738-land = d038639c71d621c43fb72d5707db1691d8188e0e (the exact head for the pair and the push).
- Next: check the stage log (transferred size small, COMMIT, BUILD, driver has `# READY1205`), tp-commit the three
  scripts, ledger entry for the staged files on yyz2-d30u08, one line to Quad as a reply on note 266f2784e7e61db4,
  `ttp obligation progress o690`, then
  `ttp detach chain1738 --idle-ok "waits on the yyz2-d30u08 lock" -- env T1738_KEY=pair T1738_PLAN=<16-clip plan> /home/smarton/fasth3/tt-metal/tt-project/t1738/chain1738.sh`
  (plan: w,plain s44; wn,n s44,42,43; wb,b s44,42,43; wc,c s44; wq,q s44; wr,r s44; tokens `<w><letter>ex4s-n243-f6-e-s<seed>`).
  If yyz2-d30u08 cannot take the pair by about 00:30 PST: yyz2-d35u02 behind the other two chains, with a note.
  Then rows, picture lines (t1713/judge1713w.py), VBench via fasth3-score --list, sheet, ROWS note, landing or miss table.

## Run 6823, state at 23:59 PST 12-12 (after compaction 5)

- Pair chain launched detached about 23:55 PST: `chain1738` (key `pair`, label `t1738-pair`, box yyz2-d30u08 behind task 1725's job).
  Log `/home/smarton/fasth3/tt-metal/tt-project/state/runs/6823/chain1738.log`, rc file beside it (`chain1738.rc`);
  chain's own logs in `/home/smarton/fasth3/data/flash-floor-79872/chain/`; records and clips land in
  `/home/smarton/fasth3/data/flash-floor-79872/out/pair/t1738-pair-<token>.{json,mp4}`.
  retry_when: `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/6823/chain1738.rc`
  CHAIN_END rc: 0 done and twin equal; 6 job failed; 7 not done after 4 jobs; 8 twin differs; 9 hung (urgent note to Quad, no reset, other box); 75 busy.
- Ledger entry #9846 (files in the lane folder on yyz2-d30u08). Line to Quad sent (reply on 266f2784e7e61db4, filed 0ee6e6d65efc184e).
- o690 progress sent about 23:51 PST; next by about 01:50 PST.
- Copy mistake to say in the hand-off: about 240 MB crossed the rate-capped copy lane in two failed staging tries before the hard-link form worked (5 files, 117 KB).
- Step-4 tools in root `tt-project/t1738/`: `judge1738.py` written (wrapper over judge1713w's unchanged `lines`; call
  `python judge1738.py <out/pair> <measures.jsonl> t1738-pair`); still to write: measure1738.sh (five commands of measure1713w.sh, pair b:n,
  seeds 44 42 43), sheet1738.sh (after pairs1713.sh, into /home/smarton/fasth3/private/flash-floor-79872/), vb.list + detached fasth3-score.
- Next: tp-commit the scripts; read the chain result once; on rc 0: measures, judge, sheet, scoring, ROWS note; then landing or miss table.
  If the timed n and b clips split across two jobs: render the pair again under a new key (one load). No start by about 00:30 PST: yyz2-d35u02 with a note.

## Run 6823, state at 00:20 PST 12-13 (after compaction 6)

- Pair job 1 (key `pair`, job t1738kpair1-075456 on yyz2-d30u08, tree d038639c71d6, build a29b7b89691c) failed after 186 s
  from my driver's guard, not the box (device closed cleanly). First error line:
  `AssertionError: t1738-pair-wbex4s-n243-f6-e-s44: the tree's floor rows [] lack 9984: not the head`
  (of the 96 modules that hold `agmm_table_floor_rows`, the cross and audio attentions hold `()`).
  Before that: the 77824 clip equals the lanes' twin by bytes (latent 4f8fb198efee2097, frames 1130b80fcce284ad), 14.95 s;
  head clips at 79872: s44 15.93 s, s42 15.52 s, s43 15.50 s (kernel builds 0). Base arm not run. Records: data/flash-floor-79872/out/in-pair/.
- Driver fixed (root commit 1e55f4129e99): one check that some module holds row 9984, `floor_rows_run` is the union over modules.
- ltx-rt moved to f262f850d736 (3 commits, none on the Flash pipeline file or the transformer). Land commits rebased:
  branch `ttp/t1738-land2`, head **94b7a8b198b3** (parent 00ccca32be52). CPU: 90 passed, 2 skipped (Flash, trace release,
  transformer switch test files; build 7521c0d87053). `ttp/t1738-land` (d038639c71d6) is kept for the record only.
- Scripts take the chain key (`T1738_KEY`, root commit 3a24624c452d). Re-run of the whole pair in one job on 94b7a8b198b3:
  stage: `ttp detach --step none stage1738c -- env T1738_KEY=pair2 tt-project/t1738/stage1738.sh 94b7a8b198b3 a29b7b89691c tree-d038639c71d6`
  chain: `ttp detach --idle-ok "waits on the yyz2-d30u08 lock" chain1738b -- env T1738_KEY=pair2 T1738_PLAN=<the 16-clip plan, in chain1738.lock of run 6823> tt-project/t1738/chain1738.sh`
  records land in data/flash-floor-79872/out/pair2 (label t1738-pair2).
- After CHAIN_END rc=0: `T1738_KEY=pair2 tt-project/harness/bin/fasth3-cpu tt-project/t1738/post1738.sh` (detached), then
  `T1738_KEY=pair2 tt-project/t1738/vb1738.sh` and the scoring list through fasth3-score (detached), ROWS note, then landing
  (ponytail, slop, checks, `ttp push --detach` from ttp/t1738-land2) or the miss table.

## Run 6823, state at 00:24 PST 12-13 (after compaction 7)

- Pair job 2 done: key `pair2`, job t1738kpair21-080907 on yyz2-d30u08, tree 94b7a8b198b3, build a29b7b89691c (both arms),
  one job, one model load, CHAIN_END rc=0, twin equal by bytes. Records and clips: `/home/smarton/fasth3/data/flash-floor-79872/out/pair2`.
- Seconds a clip, head (n, floor at 79872) against base (b, table): seed 42 15.51 / 16.42, seed 43 15.47 / 16.41,
  seed 44 15.87 / 16.42: faster by 0.91, 0.94, 0.55 s. Kernel builds 0 in all timed rows, none first of kind.
- Bytes: plain s44 = c s44 = the lanes' twin (latent 4f8fb198, frames 1130b80f, sound e72f3fe5).
  Portrait q (head) = r (base): latent 2a06c41c, frames b78e196f, sound 3ca8f841. Seconds q 17.64, r 17.28 (one clip each).
- Land branch `ttp/t1738-land2` head b81e9c0ca24f (94b7a8b198b3 + comments only); ponytail pass on 94b7a8b198b3
  (`$TTP_RUN_DIR/ponytail.json`). Ledger entry #9851 for the staged tree on yyz2-d30u08.
- Running detached (run folder 6823): `post1738` (measures, judge, sheet: writes ROWS-pair.md and
  `/home/smarton/fasth3/private/flash-floor-79872/`), `vb1738` (fasth3-score --list vb.list, 12 rows).
- Next: when post1738.rc and vb1738.rc exist: read `/home/smarton/fasth3/data/flash-floor-79872/ROWS-pair.md`, add the
  build line, the `gap:` line (target 8.0 s) and the VBench rows, send the ROWS note, then land from `ttp/t1738-land2`
  (rebase if the tip moved; `ttp push --detach`) if every line holds on every seed, else the miss table and no push.

## Run 6823, state at 00:25 PST 12-13: hand-off `waiting` on the post step, the scoring and the checks

- Speed rows are final: `tt-project/t1738/ROWS-speed.md` (root commit e884da7c605e; copy in
  `/home/smarton/fasth3/data/flash-floor-79872/ROWS-speed.md`): head against base 15.51/16.42, 15.47/16.41, 15.87/16.42 s
  (seeds 42, 43, 44): 0.92, 0.94, 0.54 s faster; denoise 0.94-0.95 s less on every seed; steady forward 2.268 against
  2.423 s. Seed 44's head clip paid 0.40 s of prompt encode (cache miss). It holds the reconcile, bytes and gap lines.
- Detached in run folder `/home/smarton/fasth3/tt-metal/tt-project/state/runs/6823` (rc file = ended):
  - `post1738` (started 00:19 PST; each measure takes over 4 min on the loaded host, 15 measures): writes
    `/home/smarton/fasth3/data/flash-floor-79872/measures.jsonl`, `audio.jsonl`, `ROWS-pair.md` (judge1738.py: rule lines 2-6
    per seed, VERDICT lines) and the sheet in `/home/smarton/fasth3/private/flash-floor-79872/`; last log line `POST1738_END fail=.. pairs=.. measures=..`.
  - `vb1738`: `fasth3-score --list /home/smarton/fasth3/data/flash-floor-79872/vb.list` (12 rows on yyz2-c31u02; logs in
    `/home/smarton/fasth3/data/flash-floor-79872/vb/<tag>.log`, tags `t1738-{b,n}-s{44,42,43}-{imaging,motion}`, each with a `VB {json}` line).
  - `checks1738`: `ttp checks --target origin/ltx-rt` on the land head b81e9c0ca24f, run in the land worktree
    `/home/smarton/fasth3/data/flash-floor-79872/land` (branch `ttp/t1738-land2`; the push must run there, the task
    worktree stays on its task branch). Remove it with `git worktree remove` once the landing is over.
- Next run, in order:
  1. Read ROWS-pair.md (VERDICT lines; any MISSED, VOID or not measured), the VB lines (task 1713's V line: imaging quality
     not more than 0.004 under and motion smoothness not more than 0.001 under, three-seed mean), `audio.jsonl`, and look
     at the pair pictures of the sheet (tile seams, artifacts).
  2. One ROWS note: ROWS-speed.md's lines + the per-seed picture table + VBench + sheet path + the shapes option taken
     (the fast entry at 79872 only for 1344x768 first+last; 1536x672 and 768x1344 keep the table without the floor).
     `ttp obligation progress o690`.
  3. All held on every seed: in the land worktree, rebase onto origin/ltx-rt if the tip moved from f262f850d736 (then
     checks again), `ttp push --detach`, hand off `waiting` on `ttp push --result <marker> --pushed`. A line missed: no
     push, the miss table per seed with the sheet path, hand back (the coordinator decides).
  4. After the landing: `ttp note "landed: <sha> ..."`; one device job on the landed tip on the tip's own build (key
     7521c0d87053: yyz2-d35u02 has it, gate `tt-project/t1731/gate1731.sh`, lane line in `bin/fasth3-lanes.txt`; else the
     project host's broker with `blx04 reason:` and TT_METAL_HOME=<the staged tree> in the job env, one FastH3 job at a time);
     the serve line unless it already names the tip or a later one; the reply on sulphur's note 624a6cec1f04faea (tip, side
     effect (c): the tree's own ladder packs the 768x1344 clip to 79872 instead of 82688; the guard's extra program set at
     79872 for portrait: 70 kernel builds, 18.02 against 17.64 s on the warm-up clip here) `[Authored by AI]`;
     `fasth3-gap-row` (no row key of fasth3-rows-owners.json names Flash: say so if none fits); `ttp obligation receipt o690`.

## Task 1747 (fix of review 1746), state at 00:45 PST 12-13

- Review 1746's finding is a decision, not a defect: no code change, NO PUSH.
- Records confirm it (/home/smarton/fasth3/data/flash-floor-79872/ROWS-pair.md, lines 29-56): speed holds on every seed
  (head / as served 15.51/16.42, 15.47/16.41, 15.87/16.42 s for seeds 42/43/44); picture line 5 MISSED on seed 42
  (frame 120 detail 90%, 0.899 against 0.90) and on seed 43 (frame 120 luma +2.54 grey against 2.0); seed 44 holds lines 3-6;
  lines 3, 4, 6 hold on all seeds; VBench line holds (imaging -0.0002, motion -0.0001, review 1746).
- Sheet with the playable pairs (base left, head right): /home/smarton/fasth3/private/flash-floor-79872/index.html (15 mp4, ROWS-pair.md beside it).
- The one ROWS note is sent. The coordinator decides (rule of message id 3135): proposal to the user with the pairs, or shelve.
- If the user says yes: land head b81e9c0ca24f, branch ttp/t1738-land2 in the land worktree
  /home/smarton/fasth3/data/flash-floor-79872/land (rebase there if origin/ltx-rt moved from f262f850d736, checks again),
  ttp push --detach there, one job on the landed tip on the tip's own build, reply on sulphur's note 624a6cec1f04faea
  (side effect (c): the tree's own ladder 82688 -> 79872 for 768x1344; extra warm trace: 79872 with floor 16.28 s with
  40 kernel builds, portrait 18.02 s with 70), landed note, fasth3-gap-row matmuls, receipt o690.
- If shelved: git worktree remove the land worktree; 79872 stays as served.
- Ledger entries 9846 and 9851 on yyz2-d30u08 (staged trees in FastH3's lane folder) are still open.

## Task 1747, run 6869: state at 01:00 PST 12-13 (supersedes the NO PUSH section above)

The coordinator's Update of 00:48 PST (rule of message id 3135): the change LANDS with its two line-5 misses told.
- LANDED 00:55 PST: `ttp push` pushed b81e9c0ca24f5c711c50210c0ec4e82d5ad01898 to origin/ltx-rt (fast-forward from
  f262f850d736, no rebase). Marker tt-project/state/pushes/t1747-20261213-084755-230604.json.
- Ponytail lane on f262f850d736..b81e9c0ca24f: verdict pass. Its side note for the serving note: on a ladder that has
  79872, first-only / last-only requests packing into (75776, 79872] now pad to 81920; 79872 holds two traces.
- `landed:` note sent (commit link, per-seed table with the two misses marked, pairs sheet path, no person watched).
- Build key of the tip: 7521c0d87053 (same as f262f850d736).

Left, in order:
1. One device job on the tip: yyz2-d35u02 (lock free at 00:59 PST; blx04 broker only if d35u02 is not free).
   Stage: `tt-project/t1731/stage1731.sh tree b81e9c0ca24f` under `ttp lock --cpu yyz2-d35u02`; driver
   tt-project/t1738/drive_flash1738.py to the box as in/t1738/drive_flash1738.py; job script = job1731.sh variant
   (as t1738/job1738.sh); tasks file: T1588_TREE=tree-b81e9c0ca24f, T1713_DENSE=2048, T1713_PAD=n:0:L.
   Plan: wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,wnex4s-n243-f6-e-s44,nex4s-n243-f6-e-s44, budget 570.
   Pass: ex4s latent sha256 starts 4f8fb198efee2097, frames 1130b80fcce284ad; nex4s steady forward about 2.27 s.
2. Serve line (line 1 of /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt) to b81e9c0ca24f; reply to sulphur on
   note 624a6cec1f04faea.
3. fasth3-box-hours, ledger entry, fasth3-gap-row (no Flash row: say so), `ttp obligation receipt o690`, tp-commit,
   result.json in run 6869 (done, no_push naming the landed commits).

## Task 1747, run 6869: state at 01:04 PST 12-13 (after the 4th compaction)

- Landed 00:55 PST: b81e9c0ca24f5c711c50210c0ec4e82d5ad01898 on origin/ltx-rt (ttp push, fast-forward from f262f850d736). `landed:` note sent.
- Tip tree staged on yyz2-d35u02 (`tt-project/t1747/stage1747.sh`, tree-b81e9c0ca24f over build-7521c0d87053); change ledger entry 9866 (expires in 3 days; undo in the entry).
- Tip job: `tt-project/t1747/tip1747.sh`, detached as `tip1747` (pid 1841669). Job tag t1747tip-090242, started 01:02:47 PST, 537 s to its deadline.
  Log `tt-project/state/runs/6869/tip1747.log`, rc `tt-project/state/runs/6869/tip1747.rc`; files `/home/smarton/fasth3/data/t1747/tip/t1747tip-090242.{log,verdict,flash.tail}`.
  Pass = `TWIN ... BYTES_EQUAL` (latent 4f8fb198efee2097, frames 1130b80fcce284ad) and `SERVED ... FAST_ENTRY` (steady forward about 2.27 s), rc 0.
- Both scripts committed in the root by tp-commit ebe822b54d35.
- Next, only if the job passes: rows file `/home/smarton/fasth3/data/tipjobs/b81e9c0ca24f5c711c50210c0ec4e82d5ad01898.md` (format of the a23a4f6660ac one);
  back up `/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt` and move line 1 from a23a4f6660ac to the tip, add a `told miss on serve:` line for the two line-5 misses;
  reply to sulphur on note 624a6cec1f04faea; `bin/fasth3-gap-row` (no Flash row known); `ttp obligation receipt o690`; `tp-commit --check`; result.json in run 6869 (`done`, `no_push`, outcome landed).
- If the job fails: last 20 log lines and first error line in the hand-off; a hang or failed device open: stop, one urgent note to Quad, the other box (blx04 broker, `blx04 reason:` line).

## Task 1747, run 6869: finished 01:12 PST 12-13

- Tip job t1747tip-090242 on yyz2-d35u02 passed 01:05 PST (155 s, rc 0, `1 passed`, clean device close, lock released): the 77824 clip equals the lanes' twin by bytes
  (latent 4f8fb198efee2097, frames 1130b80fcce284ad, sound e72f3fe53ece761c); the served-length clip (seed 44, rung 79872) took the fast entry: steady forward 2.27 s,
  15.85 s a call, 1-minute load 11.3, equal by bytes with the pair's head clip on yyz2-d30u08. Files: /home/smarton/fasth3/data/t1747/tip/.
- Rows: /home/smarton/fasth3/data/tipjobs/b81e9c0ca24f5c711c50210c0ec4e82d5ad01898.md. Box-hours row added (155 s).
- Serve line moved 01:07 PST from a23a4f6660ac to b81e9c0ca24f (backup LTX-RT-SERVE.txt.bak-1213a); a `told miss on serve:` line added as line 28.
- Landing note to sulphur sent as a reply on its note 624a6cec1f04faea: our note ce61980d13b821eb (text: tt-project/t1747/NOTE-sulphur.txt, root commit 5970dd27aea0).
- Progress recorded on order o690. No gap row is for Flash (fasth3-rows-owners.json): none written.
- Ledger entry 9866 (staged tip tree on yyz2-d35u02, files only) stays open until it expires in 3 days.
- Nothing left but result.json.
