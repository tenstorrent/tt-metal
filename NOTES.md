# Task 1656 notes (state of 2026-12-09 14:30 EST, run 6365). Read this first.

## STATE 14:30 EST, run 6365 (this section wins over every older one below)
- ENDED BY THE STOP CONDITION OF STEP 2: neither the wide intermediate nor ff1 alone keeps the hard lines. Nothing
  landed, no six-seed arms, no sulphur note, no gap row, no serve-file change. The deliverable is the proposal:
  tt-project/t1656/PROPOSAL.md (tables, seconds with load, pairs in tt-project/t1656/pairs/, tables in tables/).
- Verdicts (seeds 44/42/43, first + last 10 s, against fl1656c-base, rule PICTURE-RULE.txt):
  fac (both, bf16 between): MISS, fur f8 +0.11 +0.19 +0.06, f24 +0.10 +0.10 +0.13.
  wide (both, float32 between): MISS, fur f24 seed 43 +0.06, luma f24 +0.3 on seeds 44 and 42, luma f0 seed 43.
  ff1 only: MISS, seed 42 fur f8 +0.13 and f24 +0.07; seed 43 luma f0 +0.2 and f120 +0.6. Seed 44 alone passes.
  to_qkv only: MISS, seed 43 fur f24 +0.09 (line 0.03); everything else within the hard lines. Closest arm.
- Which layer: no single one. Mean fur gaps f8/f24: fac +0.12/+0.11, wide +0.05/+0.033, ff1 +0.037/+0.027,
  qkv +0.033/+0.013. ff1 costs more than to_qkv.
- Seconds (mixed jobs, loads differ): base 14.84, fac 14.39, wide 14.38, ff1 14.52, qkv 14.66 (post/SEC-c1..c3.txt).
- Eye reads (EYE-cheap.txt): first reads said softer at f24 on every seed for all four arms; the second look
  (14:17 EST) did not confirm them for qkv seed 42. The reads over-call; verdicts rest on the numbers.
- Code kept, not landed: local tags archive/t1656-flash-factored-exp-6cee4bafa804 and
  archive/t1656-flash-factored-fold-9bde64099fa8 (worktrees /home/smarton/fasth3/data/t1656/exp and fold).
- Cleanup: yyz2-c31u02 folder removed, ledger 8738 closed. yyz2-d30u08 done 14:24 EST under its lock (clean1656.sh,
  rc 0): 20 mp4 fetched to blx04 /home/smarton/fasth3/data/t1656/vid; removed /mnt/raid/smarton/fasth3-d30u08/t1656,
  /mnt/raid/smarton/fasth3-t1656 and the three weight-cache folders ..._914cbb9c38f9_factored_{ec86e9a3,e5c8d25c,204a9518}.
- Published: task branch pushed to origin under its own name (head bfa8f11c107c at that time) so the links resolve.
- Exact next step: none for this task (ended by the stop condition). Follow-ups in result.json of run 6365: six seeds
  of to_qkv only; the yyz2-c21u08 clean-up once the box is back.
  yyz2-c21u08 (task 1634's files, ledger 8583; undo1634c.sh, undo1656.sh) is OUT until the coordinator says it is
  back: left as a follow-up.
- Next step if anyone resumes: only the follow-up of the hand-off (six seeds of to_qkv only), as a new task.

## STATE 13:45 EST, run 6357 (older)
- FIRST note sent 13:38 EST (fac numbers + c1 seconds). Obligation progress o569 recorded 13:40 EST.
- fac (both layers) against base, seeds 44/42/43, post/QUAL-fl1656c-fac-vs-fl1656c-base.txt, eye read in
  tt-project/t1656/EYE-cheap.txt (written before the numbers): MISS. fur f8 gaps +0.11 +0.19 +0.06 (rule 0.11 a seed),
  fur f24 gaps +0.10 +0.10 +0.13 (rule 0.03), chest softer at f24 on all seeds, bg 1.093/0.827/1.046 ok.
  This is task 1634's softening again, on a second box and on the balanced-pins base.
- Chain c1656b (run dir 6342: c1656b.log / c1656b.rc; `chain1656.sh c2 pic c3 pic`, INPLACE) started 13:35:51 EST:
  fetches the wide/ff1 mp4s (slow tunnel), then post c2 (post/SEC-c2.txt), then rows of wide and ff1 in place on the
  lane (chain/yyz2-d30u08/rows-<arm>.log), then the c3 qkv job and its rows.
- /home/smarton/fasth3/data/t1656/rows1656/NOVID exists: rows1656.sh leaves the videos (part c) on the lane. Remove
  it and run the pair's rows again to fetch them (six-seed verdict, proposal pairs).
- Per pair when its table exists: chest sheets by eye FIRST (append to EYE-cheap.txt), then
  `python3 tt-project/t1656/scatter1656.py --allow tt-project/t1656/ALLOW-rule.json <QUAL table>`, rule 4.
- 13:42 EST: post/SEC-c2.txt exists. wide 14.509/14.276/14.343 s (load 5), ff1 14.672/14.418/14.458 s (load 7-8), base (c1
  job, load 36-44) 14.958/14.732/14.822: wide -0.46 s, ff1 -0.32 s, MIXED jobs (not a clean pair). Note sent 13:43 EST.
- 13:42 EST: the wide rows wait on the lane lock (task #1661's chain t1661-chain6 holds yyz2-d30u08 since 13:41 EST).
- Hand-off of run 6357: `waiting` on tt-project/t1656/probe1656b.sh (0 once the wide and ff1 tables and chest sheets are
  here, or the chain ended). Proposal pairs: tt-project/t1656/pairs1656.py (run with the project python through
  fasth3-cpu) -> /home/smarton/fasth3/data/t1656/post/pairs/PAIR-<pair>-s<seed>-chest.png (fac pairs are made).
- Landing reminder (spec step 4): if both cells hold, the factored weights go ON by default with the off value
  MINIMAX_H3_FLASH_FACTORED=0: the land branch needs that default change on top of the fold branch
  (pipeline_minimax_h3_flash.py: `raw = os.environ.get(FACTORED_FLAG) or "0"`), and for wide the WIDE default too.

## STATE 13:17 EST (older)
Done on the device (yyz2-d30u08, tree 6cee4bafa804, first + last hedgehog ex4, 1344x768, 243 frames, seeds 44 42 43):
- c1 job k1656c11-172001 12:20:00-12:26:43 EST rc 0: base + fac. Seconds in post/SEC-c1.txt (call, 1-min load):
  base 14.958 / 14.732 / 14.822 s (load 36-44), fac 14.551 / 14.292 / 14.316 s (load 17-18); mean 14.837 -> 14.386 =
  0.45 s saved; forward 2.133/2.152/2.158 -> 2.069/2.084/2.086 s. Loads differ between the arms: say so.
- c2 jobs k1656c21-180000 (wide, 146 s, rc 0) and k1656c22-180406 (ff1): the ssh route dropped during both ff1 runs
  (rc 255 = "ssh: connect to host 127.0.0.1 port 2251: Connection refused", route down), but the ff1 job ran on on
  the lane: wide and ff1 clips of all three seeds exist on the lane and are packed (pack-c2.log PACK_END rc=0);
  their json records are on blx04. No SEC-c2.txt yet (the chain was stopped before post).
- Twin: fl1656t-base seed 44 on yyz2-c21u08 (job k1656t1-172823) equals fl1656c-base seed 44 of yyz2-d30u08 on all
  five sha256 (post/TWIN-t.txt: MATCH). yyz2-c21u08 is OUT for device jobs until the coordinator says it is back
  (update 13:12 EST, Quad's tray test, about 4 h from 13:00 EST).
- No fur row yet. Why: the yyz2 tunnel gives about 0.25 MB/s a stream (ten or more streams share it) and drops;
  a clip's frames are 156 MB and the old route moved each twice (lane -> blx04 -> yyz2-c31u02). c1's seed 44 frames
  failed to arrive after 3 tries (12:59 EST).
Route change (commit 4dbc43afe19c, drivers): picture rows run IN PLACE on the lane under its exclusive lock, frames
never leave the lane. `rowslane1656.sh <lane> <ARM> <BASE> <case>` (exit 7 = run again, 75 = occupancy says stay
off); chain option `INPLACE1656=1` (no pack, only small files fetched, pic = rows in place). d30u08 has no checks
venv: the lane's own venv python is used; ffmpeg is pushed once from blx04's cache
(/home/smarton/fasth3/data/t1656/rows1656/ffmpeg, 194 MB) into /mnt/raid/smarton/fasth3-t1656 on the lane.
The in-place mode has NOT finished a run yet: the hold timeout, --stop and the ordered fetch are unproven.

RUNNING (detached, run dir /home/smarton/fasth3/tt-metal/tt-project/state/runs/6342):
- `rl1656fac3`: rowslane1656.sh yyz2-d30u08 fl1656c-fac fl1656c-base ex4s-n243-f6-e (--retry 3 --retry-rc 7); at
  13:15 EST pushing ffmpeg (5 rsync streams). Log also in
  /home/smarton/fasth3/data/t1656/rows1656/fl1656c-fac-vs-fl1656c-base.lane/rows.log.
  Result: post/QUAL-fl1656c-fac-vs-fl1656c-base.txt + post/fl1656c-fac-vs-fl1656c-base/ (look pages).
- `c1656b`: after1656.sh waits for rl1656fac3.rc (at most 40 min), then
  `INPLACE1656=1 BOX1656=yyz2-d30u08 chain1656.sh c2 pic c3 pic` (c2's clips exist -> records, SEC-c2.txt; rows of
  fac, wide, ff1 in place; c3 = qkv job about 150 s; its rows).
  retry_when: ttp detach --check <run dir>/c1656b.rc
- Stopped by me at 13:13 EST: `c1656` (old route, was fetching 936 MB of c2 frames) and `r1656fac`.

ON WAKE (in order):
1. `fasth3-run-state` if compacted; `cat <run dir>/rl1656fac3.rc c1656b.rc`; tail both logs (cut -c1-250).
   A failed in-place run: read its last 20 lines and first error; fix rowslane1656.sh/rows1656.sh (mv a temp over),
   relaunch the pair by hand. If the lane's lock wait passes 15 min: f201 route of the 13:12 EST update (twin first).
2. Per pair (fac, wide, ff1; qkv): chest crops by eye per seed FIRST (post/<pair>/ look pages: softer/same/sharper
   at f8, f24, written down), then `tt-project/t1656/scatter1656.py --allow tt-project/t1656/ALLOW-rule.json
   post/QUAL-<arm>-vs-fl1656c-base.txt`; rule 4 of PICTURE-RULE.txt.
3. One `ttp note "FIRST: ..."`: fur f8, f24 per arm against the rule (0.11 / 0.03 a seed), seconds per arm with the
   1-min load (SEC-c1.txt, SEC-c2.txt).
4. Arm that holds -> six seeds both cells on yyz2-d30u08 with INPLACE1656=1 (RUN-1656.txt line 4), seconds rows both
   arms in one job; then land from the fold branch (sizes: fac 314, ff1 346, wide 431 added lines; over 400 needs a
   `why this size:` line the spec lacks -> note + blocked, or trim). None holds -> proposal with pairs, name the layer.
5. Cleanup step 7 (c21u08 only when it is back; d30u08: undo1656.sh + rm /mnt/raid/smarton/fasth3-t1656 there;
   c31u02: /mnt/raid/smarton/fasth3-t1656 and close its ledger entry). `ttp obligation progress o569` every 2 h.


## RUNNING NOW (launched 12:11 EST, run 6342)
- Cheap checks chain on yyz2-d30u08 (yyz2-c21u08 was held by task 1660): detached `c1656`,
  `BOX1656=yyz2-d30u08 chain1656.sh c1 c2 pic c3 pic`; log/rc: tt-project/state/runs/6342/c1656.{log,rc}.
  Code staged: X head 6cee4bafa804 (C1 948557e8ae3b, C2 9ce075bf998a, C3 6cee4bafa804 on ltx-rt 1eb139608025; 101 CPU tests pass).
- Twin: detached `t1656` = `twinwait1656.sh <c1656.rc> yyz2-c21u08` (waits for fl1656c-base seed 44 on blx04, then stage t
  on yyz2-c21u08); rc: tt-project/state/runs/6342/t1656.rc. A later run's rc files are in that run's folder: relaunch the
  same lines to adopt (the chain resumes: done labels are skipped).
- Stop path ported (commit 8e5a9d6ede8c; job1656.sh sha256 303fc49420b0...; dry1656.sh 7 of 7 ok); note sent.
- DO NOT leave X dirty or move its HEAD while a chain may still launch (the chain refuses a dirty X). Review fold-in work
  (step 6 below) goes in a second worktree on top of 6cee4bafa804.

## Review fold-in of 1634 (step 5) DONE 12:24 EST, worktree /home/smarton/fasth3/data/t1656/fold (branch ...-fold, not pushed)
- Branch = ltx-rt 1eb139608025 + C1 948557e8ae3b + C4 656dc01bd4e8 (log line says what was kept; parse-only test lines
  cut; test_a_kept_pair_lands_on_its_block_s_new_index_past_a_dropped_block) + C2' e3a369a49044 + C3' 9bde64099fa8.
  CPU tests: C4 97 passed, final head 102 passed. Added lines against the tip: C4 314, C2' 346, C3' 431.
  (a) sharded weights already load dense (checked through the real _build_transformer), (b) assert pad >= 0 and
  (d) _FACTORED_RANK_STEP = 128 were already in C1. C4 was committed with SKIP=check-models-do-not-import-tests (the hook
  fails on untouched models/tt_dit/tools/diffvae_bench.py:756).
- LAND FROM THIS BRANCH: fac -> C1 + C4 (314 lines); ff1 alone -> + C2' (346); wide -> + C3' (431: over 400, the spec has
  no `why this size:` line -> ttp note the reason and hand off blocked before the push, or cut test lines).
  The device arms ran 6cee4bafa804 (X); the land head differs only by C4 (no forward change): the one device run on the
  exact head through the switch covers it.
- q/k/v separate up matmuls (estimate, not timed: lane time went to the arms): to_qkv dense is 5376 -> 21504 (3 x 7168);
  the pair is down 5376 -> r and a block-diagonal up r -> 21504 (two-thirds zeros), r = q+k+v ranks padded to 128, at
  most 1024. Multiply work a token at r = 1024: dense 115.6 M, pair 27.5 M, separate ups 12.8 M. The pair saved 16.9 ms
  a forward for 88.1 M less work; separate ups remove 14.7 M more: about 2.8 ms a forward by proportion, far under the
  20 ms bar. Not built.

## ON WAKE
1. `grep -E 'stage|CHAIN|FAILED' <c1656.log> | tail`; post/SEC-c1.txt, SEC-c2.txt, TWIN.txt (D=/home/smarton/fasth3/data/t1656).
2. Chest crops by eye first (post/<pair>/ look pages, per seed softer/same/sharper), then
   `scatter1656.py --allow tt-project/t1656/ALLOW-rule.json post/QUAL-<arm>-vs-fl1656c-base.txt`, rule 4.
3. One `ttp note "FIRST: ..."`: fur f8/f24 per arm against the rule, seconds per arm with the 1-minute host load.
4. Arm that holds -> six seeds: `BOX1656=<lane> ARM1656=<arm> ttp detach e1656 --idle-ok "waits on the lane lock" --
   tt-project/t1656/chain1656.sh e1 e2 a1 a2 pic`. Neither wide nor ff1 holds -> stop condition (proposal with pairs).

## Done
- Picture rule: `tt-project/t1656/PICTURE-RULE.txt`, commit c63d0f9bd5b3 (never rewritten). Numbers also in
  `ALLOW-rule.json` (use `scatter1656.py --allow tt-project/t1656/ALLOW-rule.json <table>`). Fur hard lines on first + last:
  f8 gap <= 0.11 a seed, <= 0.05 six-seed mean; f24 <= 0.03 a seed, <= 0.02 mean. Background ratio <= 1.10. Luma falls in 3d.
- Scatter of the rounding-only pair (pins against base, 1634's clips, seeds 44 42 43): `SCATTER-rounding-only.txt`.
  Finding: pins alone read fur f8 on seed 44 as 1.81 against 1.92 (gap +0.11), the same size as 1634's "miss" there.
  The softening to hunt is 1634's facbal against bal: f8 +0.11 +0.19 +0.06, f24 +0.10 +0.10 +0.13.
- Picture-rows route on yyz2-c31u02: `rows1656.sh <ARM> <BASE> ex4s-n243-f6-e|mos-n243-f6-t` (seeds by `T1656_SEEDS`),
  reproduces 1634's table exactly. It needs `out/<label>` under /home/smarton/fasth3/data/t1656/out/. RUN IT ONLY DETACHED
  (`ttp detach <name> --lock yyz2-c31u02 -- ...` or the chain's `pic` stage): it holds the c31u02 lock for minutes.
  Exit codes: 0 ok, 1 no table, 9 a tool failed, 3 input missing, 4 route failed, 5 job gone, 6 over ROWS1656_MAX.
- Code, worktree X = /home/smarton/fasth3/data/t1656/exp, branch `ttp/t1656-flash-factored-weights-find-the-layer-th-exp`,
  base a3bcb6465a02 (NOT the tip), not pushed:
  C1 8b89345165a8 port of 312cd588a078 with 1634's nits; C2 b7d0d2b53350 layer choice (0|1|ff1|to_qkv);
  C3 5c6e46b7ae4d MINIMAX_H3_FLASH_FACTORED_WIDE=1 (float32 between down and up). 95 CPU tests pass on C3:
  from X: `B=/home/smarton/fasth3/data/builds/a29b7b89691c; export TTP_NO_DEVICE=1 TT_METAL_HOME=$B PYTHONPATH=$PWD:$B/ttnn:$B/tools LD_LIBRARY_PATH=$B/build_Release/lib;
  ttp clip -- /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest --rootdir=. --confcutdir=. models/tt_dit/tests/models/minimax_h3/test_flash_minimax_h3.py models/tt_dit/tests/models/minimax_h3/test_trace_release_minimax_h3.py models/tt_dit/tests/unit/test_minimax_h3_mm_fidelity.py -q`
  The 10 new or changed tests fail on c1c2bd5c8ad3 without the code (checked in a temporary worktree).
- Device chain (drivers in `tt-project/t1656/`, how to run: `RUN-1656.txt`), dry run passes, never run on a lane:
  `BOX1656=yyz2-c21u08 ttp detach s1656 --idle-ok "waits on the lane lock" -- tt-project/t1656/chain1656.sh s` (op spike)
  `BOX1656=yyz2-c21u08 ttp detach c1656 --idle-ok "waits on the lane lock" -- tt-project/t1656/chain1656.sh c1 c2 c3 pic`
  `BOX1656=yyz2-d30u08 ttp detach t1656 --idle-ok "waits on the lane lock" -- tt-project/t1656/chain1656.sh t` (twin)
  `BOX1656=yyz2-c21u08 ARM1656=<fac|wide|ff1|qkv> ttp detach e1656 --idle-ok "waits on the lane lock" -- tt-project/t1656/chain1656.sh e1 e2 a1 a2 pic`
  c1 = base + fac, c2 = wide + ff1, c3 = qkv (first + last, warm + seeds 44 42 43, labels fl1656c-*); e*/a* = step 3.
  Outputs: /home/smarton/fasth3/data/t1656/{out,post,chain}; post/SEC-<stage>.txt, post/TWIN.txt, post/SPIKE.txt.
  1634's two-arm job took 305 to 308 s; jobs are capped at 570 s (never 1200).

## Next steps, in order (1 and 2 are DONE in run 6342)
1. BEFORE ANY DEVICE JOB (coordinator 11:47 EST): port the proven stop path into `job1656.sh` per `PORT-STOPPATH.md` in the
   t1658 folder (stop file first, SIGTERM at 4 s, no SIGKILL, device closed before the body exits), run `dry1649.sh` of the
   t1649 folder with the body's name (7 of 7), restage, `ttp note "update: stop path ported <sha256>"`.
2. Rebase X onto the ltx-rt tip (c1c2bd5c8ad3 or later; merge check was clean), rerun the CPU tests. Both arms of a pair
   and the base come from that one tree.
3. Freeze (coordinator 11:18 EST): device jobs only on yyz2-c21u08, yyz2-d30u08 or f201 (after its broker status and
   `ttp occupancy f201 --step test`); nothing on cs04, f202, f301, f302 or blx04's device; no heavy CPU on blx04.
4. Step 2: launch `s`, `c1 c2 c3 pic` on yyz2-c21u08 and `t` on yyz2-d30u08, hand off waiting on the chain rc.
   Twin first: c21u08 `fl1656c-base` seed 44 against d30u08 `fl1656t-base` (equal sha256 of noise, latent, frames, audio).
   Read seed 44 (42, 43 beside) by rule 4, chest crop by eye BEFORE the numbers. `ttp note "FIRST: ..."` with fur numbers
   and the seconds of (a) wide and (b) ff1. Doubts on wide: it may overflow L1 (float32 through the collectives); the
   matmul reads its input at about 6 mantissa bits at LoFi/HiFi2, so wide may change little. A code-free extra arm:
   MINIMAX_H3_FF_UP_MM_FIDELITY / MINIMAX_H3_QKV_MM_FIDELITY at HiFi3 or HiFi4. If neither (a) nor (b) keeps the hard lines:
   say which layer costs the fur, post the pairs as a proposal, end (stop condition).
5. Step 3: six seeds, both cells, base against the chosen arm, both arms in ONE job on one box; seconds rows with the
   job's real 1-minute host-load range; `fasth3-score` for VBench; difference videos.
6. Before landing, fold in the review of 1634 (coordinator 10:48 EST): (a) switch on + text with sharded weights raises at
   build: load dense as the reference task does; (b) a negative pad cuts weights silently in linear.py: refuse it;
   (c) fix the log line "factored linears densified" when pairs are kept; (d) name the bare 128 (rank pad); cut the test
   line that only checks how the switch value is parsed; add a test that renumbers a factored block after a dropped one;
   write in the notes what separate up matmuls for q, k, v would save (the joined up weight is two-thirds zeros); build
   that only at 20 ms a forward or more and only if it holds the rule.
7. Step 4 landing as the spec says (land branch off the tip with only this change's commits; drop C3 unless wide is
   chosen, C2 only if ff1 alone is the answer; checks, review, ponytail, one device run through the switch, push, landed
   note, sulphur note, gap row, serve file line 1 with backup, fasth3-serve-stale). 312cd588a078 never had a device run.
8. Cleanup (follow-up 17571 folded in): on yyz2-c21u08 remove 1634's spike-stage files and the two weight-cache folders
   of its prime job (log k1634p1-121529.log under /home/smarton/fasth3/data/t1634/chain/) plus what `undo1634c.sh` and
   `undo1656.sh` cover, each step under the lane lock, only FastH3's t1634/t1656 files, `ttp note` what was removed.
   On yyz2-c31u02 remove /mnt/raid/smarton/fasth3-t1656 (7.0 GB of 1634 clips copied for the rows; ledger entry open).
9. `ttp obligation progress o569 "<evidence>"` at least every 2 h; `ttp obligation receipt o569` when the deliverable exists.

## Return lines the hand-off owes
gap: (10 s text 13.99 s today, target 8.0 s, Parshwa 13.54 s, gap about 5.4 s); reconcile:; conclusion:; self_check.
