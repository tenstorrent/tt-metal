# Task 1574: Flash 10 s text and first keyframe at the author's padded lengths (73728, 75776)

State at 2026-12-08 22:40 EST (run 5966, after compaction 3).

## Done (read-only)
- Step 0: origin/ltx-rt tip 5c9369c8e26e; the Flash ladder has neither rung. Task 1560's 8cf1c0d1 and task 1561's
  f23fef0f8623 are not on ltx-rt.
- Packed length at 10 s (243 frames) 1344x768: 73386 + prompt tokens + 2024 per keyframe picture.
  Prompt tokens: mo 89, sc1 126, ex4 256. Text mo = 73475, first keyframe ex4 = 75666, first + last ex4 = 77690.
- Rung 73728 serves a 10 s 1344x768 text-alone request with a prompt of up to 342 tokens; longer keeps 76800.
- Rung 75776 serves a 10 s 1344x768 first-keyframe request with a prompt of up to 366 tokens; longer keeps 76800.
- MINIMAX_H3_AGMM_TABLE_FLOOR on or off picks the same fused-matmul blocks at 73728, 75776 and 76800 (CPU check of
  agmm_block_size), and neither rung has a floor row: arm 2c = arm 2b and 2f = 2e in programs (expect the same bytes).
- CPU env (no build of my own; eead2da1685c's dir is unfinished): B=/home/smarton/fasth3/data/builds/f1d42f712847,
  `TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools LD_LIBRARY_PATH=$B/build_Release/lib`, python of
  /home/smarton/fasth3/tt-metal/python_env, through `fasth3-cpu`, pytest under `ttp clip --`.
- blx04: `fasth3-box-health blx04` rc 1 (FastH3's blx04 resource is paused by the coordinator). Not worked around.

## Plan
1. Code (this branch): commit 1 text rung (FLASH_TEXT_RUNGS 73728, text-alone requests), commit 2 first-keyframe
   rung (FLASH_FIRST_RUNGS 75776, anchors exactly ("first",)); one CPU test each that fails without it. Same
   structure as task 1560's 8cf1c0d1 (`_own_rungs`, `_own_ladder_rungs`) so a rebase over it is easy.
2. RULE addendum /home/smarton/fasth3/private/flash/RULE-port-add-1574.txt before any clip.
3. Drivers in the project root tt-project/t1574/ (copies of t1560's: blx04-submit.sh, run1574.sh, chain1574.sh,
   go1574.sh), committed with tp-commit.
4. Device jobs (each <= 600 s, one model load, preemptable), about 5 jobs, at most 50 box-minutes:
   A flashoff (flag 0): 2a + 2d at 76800; B flashld (flag 0 + T1488_LADDER=73728,75776): 2b + 2e;
   C flashon at the exact head: 2c + 2f; S spread (flag 0 + T1488_LADDER=74752,76288); U unchanged cells seed 44.
   Text plan: wmos-n243-f6-t-s44,mos-n243-f6-t-s44,-s42,-s43. First keyframe: wex4s-n243-f6-a-s44, then 44, 42, 43.
5. Rows, pairs, VBench (fasth3-score), verdict by RULE-port-add-1526, landing per cell (ttp push), notes to sulphur.

## Code (2026-12-08 22:50 EST, after compaction 4)
- Land worktree tt-project/worktrees/t1574-land, branch ttp/t1574-flash-10-s-text-and-first-keyframe-at-th-land,
  base origin/ltx-rt tip 14036f3c9c2f (1560's and 1561's commits not on ltx-rt yet).
- H1 874dfa315fee: text rung 73728 (FLASH_TEXT_RUNGS; request without a keyframe; prompt <= 342 tokens).
  Its test fails on base: [76800, 76800, 76800, 76800] == [73728, 73728, 73728, 76800].
- H2 6e2c4d83a5d3 (on H1): first-keyframe rung 75776 (FLASH_FIRST_RUNGS; anchors exactly ("first",); prompt <= 366).
  Its test fails on H1: [76800, 76800, 76800] == [75776, 75776, 76800]. Flash test file: 42 passed at H2.
- Commits made with SKIP=check-models-do-not-import-tests: that hook scans the whole tree and fails on
  models/tt_dit/tools/diffvae_bench.py:756 (on ltx-rt since 2026-09-16, not my file). Say so in the hand-off.
- Test run: `source /tmp/t1574-env.sh` (W = land worktree, B = builds/f1d42f712847), fasth3-cpu + pytest
  models/tt_dit/tests/models/minimax_h3/test_flash_minimax_h3.py.

## Exact next step
ttp obligation progress o569; RULE addendum; drivers in the project root tt-project/t1574/ (from t1560's), tp-commit;
note the job count and box-minutes; `fasth3-box-health blx04`: still paused -> hand off waiting on it
(on_pass_cmd go1574.sh starts the chain detached).

## Device arms (design, 2026-12-08 22:52 EST, after compaction 5; nothing submitted yet)
Reuse task 1526's data root /home/smarton/fasth3/data/t1526 (trees, jit, out/<label>), driver t1526/drive_flash1526.py,
cases1526.json. One label = one broker job = one model load, <= 600 s, resumable (up to 3 jobs an arm).
- A  flashon-b1574  at base 14036f3c9c2f (as served): 2a text w+44,42,43; 2d first kf w+44,42,43; base clips of
  unchanged cells ex4s-n243-f6-e-s44, mos-n124-f6-t-s44, ex4s-n124-f6-a-s44.
- B  flashld-t1574  at base (flag 0 + T1488_LADDER=73728,75776): 2b + 2e (same 8 tokens).
- C1 flashon-h1574t at H1 874dfa315fee: 2c text w+44,42,43 + unchanged ex4s-n243-f6-a-s44, ex4s-n243-f6-e-s44, mos-n124-f6-t-s44.
- C2 flashon-h1574k at H2 6e2c4d83a5d3: 2f first kf w+44,42,43 + mos-n243-f6-t-s44 + unchanged e-s44, mos-n124, ex4-n124-a.
- S  flashld-s1574  at base (flag 0 + T1488_LADDER=74752,76288): spread arm (DENSE2) for both cells, last.
Text tokens: wmos-n243-f6-t-s44, mos-n243-f6-t-s{44,42,43}. First kf: wex4s-n243-f6-a-s44, ex4s-n243-f6-a-s{44,42,43}.
Jobs: 5-7 of at most 600 s; about 36 box-minutes expected, at most 70.
Bytes table (bytes1574.py over post1526's PAIRS): 2c vs 2b, 2f vs 2e per seed (expect SAME); unchanged cells at H1/H2
vs A; text s44 at H2 vs H1.
Templates: tt-project/t1560/{blx04-submit.sh,run1560.sh,chain1560.sh,go1560.sh,bytes1560.py}, t1526/mktree1526.sh.

## Exact next step
RULE addendum /home/smarton/fasth3/private/flash/RULE-port-add-1574.txt; write tt-project/t1574/ drivers in the project
root (sed copies of t1560's), check modes + killscan + device-lint, tp-commit; ttp note job count; box health; if paused
hand off waiting (retry_when fasth3-box-health blx04; next_step bash tt-project/t1574/go1574.sh from a worker run, then
wait on tt-project/t1574/chain1574.done).

## Drivers ready (2026-12-08 23:05 EST, after compaction 6; nothing submitted yet)
- RULE addendum written before any clip: /home/smarton/fasth3/private/flash/RULE-port-add-1574.txt (+ .sha256).
  Gain line: mean of 3 timed calls under OFF by >= 0.30 s (text) / 0.10 s (first keyframe) and more than OFF's own
  max - min. DENSE2 = flag 0 + rungs 74752 / 76288. Prediction: 2c = 2b and 2f = 2e byte for byte.
- Project root tt-project/t1574/ (tp-commit bbefa6df9f7a): blx04-submit.sh, run1574.sh (check mode ok for every arm),
  mktree1574.sh (trees of 14036f3c9c2f, 874dfa315fee, 6e2c4d83a5d3 made under /home/smarton/fasth3/data/t1526),
  chain1574.sh <B> <H1> <H2>, first1574.py (FIRST note after arm ld), bytes1574.py (BYTES-1574.txt), go1574.sh.
- Changed from the design above: a 5 s clip after a 10 s one in a process is refused by the vocoder (chain1526b.sh),
  so the 5 s unchanged cells run in jobs of their own; and b, h1, h2 run the same plan (same process history).
  Arms in order: b flashon-b1574 (B: TX, KF, e-s44), ld flashld-t1574 (B: TX, KF), h1 flashon-h1574t (H1: TX, KF,
  e-s44), h2 flashon-h1574k (H2: TX, KF, e-s44), b5 flashon-b1574s, h15 flashon-h11574s, h25 flashon-h21574s
  (5 s text + 5 s first keyframe, seed 44), s flashld-s1574 (B: TX, KF at 74752 / 76288).
  8 jobs expected, about 31 box-minutes; chain cap 12 jobs of at most 600 s.
- device-lint on the b job: lint passes, then rc 75 "FastH3's blx04 resource is paused".

## Exact next step
`tt-project/harness/bin/fasth3-box-health blx04` passes -> from a worker run: `bash tt-project/t1574/go1574.sh`
(rebases the land branch if ltx-rt moved, tree copies, starts chain1574 detached). Then wait on
`test -e tt-project/t1574/chain1574.done`; read /home/smarton/fasth3/data/t1526/RESULT-1574.txt, BYTES-1574.txt and
out/<label>/*.json; timing table (fasth3_ab.py), picture rows (t1526/qual1526.sh, verdict1526.py as models),
VBench via fasth3-score, verdict by the RULE, landing per cell (ttp checks --target origin/ltx-rt, ponytail review,
ttp push), landed notes, fasth3-gap-row, notes to sulphur, ttp obligation receipt o569.

## Chain started (2026-12-08 23:29 EST, run 5966, after compaction 9)
- The coordinator lifted FastH3's blx04 pause (update 23:17 EST); `fasth3-box-health blx04` rc 0; `go1574.sh` started
  chain1574 detached (pid 3042368; base 14036f3c9c2f, H1 874dfa315fee, H2 6e2c4d83a5d3). First job: blx04 broker
  job 343 (arm b). State tt-project/t1574/chain1574.state, log chain1574.log; rc file
  tt-project/state/runs/5966/chain1574.rc. The chain sends the `FIRST:` note itself after arm ld.
- blx04 change ledger entry #8434 (data folders, ends in 7 days).
- Result readers (project root tt-project/t1574/, tp-commit 3021f35aaaf7; self-tested on task 1526's clips):
  `fasth3-cpu python -I tt-project/t1574/time1574.py` -> R/TIME-1574.txt (+ .json; exit 3 a timed clip missing, 4 an
  arm invalid); `bash tt-project/t1574/qual1574.sh` -> R/QUAL-1574.txt, R/pairs1574/, R/vb-1574.list (resumable,
  about 200 s a heavy pair: start it with `ttp detach`; SAME-bytes pairs are skipped); VBench:
  `ttp detach vb1574 --idle-ok "waits on the scoring host" -- tt-project/harness/bin/fasth3-score --list
  R/vb-1574.list`; `fasth3-cpu python -I tt-project/t1574/verdict1574.py` -> R/VERDICT-1574.txt
  (R = /home/smarton/fasth3/data/t1526). The scripts cannot do the by-eye lines (no new artifact; numbers quoted only
  after difference videos and 2x crops agree): look at pairs1574 before any landing.
- Independent review (opus, ponytail lens) of H1 + H2, before any device job: no defect in the two named kinds;
  first + last, references, other meshes, 5 s and flag 0 unchanged; both tests fail without their commit. Findings
  to settle BEFORE landing (they change tests, comments and commit messages only, not the programs):
  1. The rungs go by request kind and packed length, not by canvas: a 10 s 21:9 or 9:16 clip has the same 73386
     tokens and takes 73728 (text) / 75776 (first keyframe) too. Say so in the commit messages and the note to
     sulphur ("a text request whose packed length is 71169-73728"), and add a portrait seed-44 pair to the
     exact-head job if it fits; else name it as not measured.
  2. Warm-up traces every rung of the ladder: each Flash load warms two more rungs (start-up time and memory).
     Read the load time and DRAM headroom from run.log / load.txt of arms h1/h2 against b; say it in H2's message.
  3. H2's message carries no measured gain: add this chain's numbers.
  Cuts: test file lines 559-562 and 573-575 (the "other kinds keep 76800" loops and the "no floor row" asserts repeat
  existing tests; keep only the prompt-boundary asserts); the helper `_flash_on_the_served_ladder` (use it in
  test_a_ladder_gains... too or drop it); write H1 with "own rungs" and the `kinds` dict form so H2 only adds a line.
- Because the cuts and a rebase over task 1560's / 1561's commits change the head, each landing cell needs one more
  job on the final head (label e.g. flashon-x1574, plan TX,KF,U through run1574.sh after mktree1574.sh): its clips
  must be byte-identical to this chain's h1/h2 clips, then the rows count for that exact head.

## Exact next step
Wait on `ttp detach --check tt-project/state/runs/5966/chain1574.rc`. Then: tail R/RESULT-1574.txt, R/BYTES-1574.txt;
time1574.py; qual1574.sh detached; VBench detached; verdict1574.py; look at the pairs. Per cell that passes: apply
the review cuts on the land branch (tests re-run, each new test shown failing without its commit), rebase onto the
ltx-rt tip, exact-head job, `ttp checks --target origin/ltx-rt`, `ttp push`, `landed:` note, fasth3-gap-row, note to
sulphur, `ttp obligation receipt o569`. A cell that misses: rows and pairs1574 to the coordinator, no landing.

## Run 6012 (00:05-00:25 EST 12-09): chain stopped, blx04 results of the old base, heads redone on the new tip

- 00:07 EST: `chain1574` stopped with `ttp detach --stop` (coordinator's updates). Jobs that ran: 343 (arm b,
  `flashon-b1574`) and 351 (arm ld, `flashld-t1574`), both at the old base 14036f3c9c2f. Nothing of ours is in the
  broker. Nothing was staged on exabox (the 00:13 EST update makes the exabox steps void).
- Rule from 00:13 EST: one FastH3 job in blx04's broker at a time; a chain submits only once
  `test -x /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-blx04-turn` passes (device-lint then answers
  75; retry no faster than once a minute). Turn order: 1577, 1584, 1586, 1561, 1574, 1573. File absent at 00:22 EST.
- Timing, old base, 3 timed calls each (s44, s42, s43), R = /home/smarton/fasth3/data/t1526:
  - text: 2a (76800) 14.28 / 14.16 / 14.14, mean 14.193 (forward 2.10); 2b (73728) 13.94 / 13.85 / 13.80, mean 13.863
    (forward 2.04). Gain 0.331 s, line 0.30, OFF max-min 0.136: PASS. Author 13.54: 0.32 s left.
  - first keyframe: 2d (76800) 14.97 / 14.66 / 14.68, mean 14.771 (forward 2.16); 2e (75776) 14.90 / 14.57 / 14.58,
    mean 14.685 (forward 2.14). Gain 0.086 s, line 0.10, OFF max-min 0.312: MISS. Author 14.20: 0.49 s left.
  - untimed first clips: 2a 107 s (first of the process), 2b 34 s, 2d 20 s, 2e 25 s (a rung's first request traces it).
- ltx-rt moved to ba296b215de6 (decode change: clips are not byte-comparable with the old-base arms) on 632e733c6260
  (which has FLASH_TEXT_RUNGS, _own_rungs, _own_ladder_rungs and the kind logic). Old heads kept as local branch
  `t1574-old-base-h2` (6e2c4d83a5d3). Land branch redone, clean, 27 added lines:
  - H1' 312dbd95a2cd: text rung 73728 (`FLASH_TEXT_RUNGS = {("t2va", 4, 8): (73728, 109568)}`).
  - H2' 1cc4de6049c8: first-keyframe rung 75776 (`FLASH_FIRST_RUNGS`, `_request_ladder` by kind).
  - each test shown failing without its commit and passing with it (38 passed). Commits made with
    `SKIP=check-models-do-not-import-tests` (the hook fails on models/tt_dit/tools/diffvae_bench.py:756, not ours).
  - build key of the tip and both heads: f1d42f712847 (shared build reused). Messages must not be amended.
- RULE-port-add-1574.txt is not rewritten; it is applied with base ba296b215de6 and the heads above.
- `qual1574` (picture rows of ld against b, old base) runs detached: rc file
  tt-project/state/runs/6012/qual1574.rc, out R/QUAL-1574.txt, R/pairs1574/, R/vb-1574.list.
- Left on the device, three one-arm jobs, each plan `$TX,$KF,$U` (about 330-360 s):
  J1 tip ba296b215de6 `flashon-b21574`; J2 H1' `flashon-x1574t`; J3 H2' `flashon-x1574k`. Chain `chain1574b.sh`,
  started by `go1574b.sh` (to write). Spread arm s only if a picture line misses without it.
  5 s cells are not re-rendered (the CPU test shows their rung choice unchanged); portrait is not measured (the
  driver is fixed at 768x1344).
- Next: write chain1574b/go1574b, tp-commit; opus review of the two commits; VBench list when qual1574 ends;
  hand off `waiting` on the turn file.

## Run 6012, state at 00:31 EST 12-09 (after the 4th compaction)

Done since the last entry:
- Project-root drivers written (not yet tp-committed at this line; see below): `tt-project/t1574/chain1574b.sh`
  (three one-arm jobs at the new tip: b2 = tip `flashon-b21574`, x1 = H1' `flashon-x1574t`, x2 = H2' `flashon-x1574k`;
  each plan text x4 + first keyframe x4 + one first+last clip, about 330-380 s, `-t 600`), `bytes1574b.py`
  (`R/BYTES-1574b.txt`), `go1574b.sh` (gate on the turn file, rebase on a moved tip + CPU tests, tree copies, detach).
- Tree copies made: `R/tree-ba296b215de6`, `R/tree-312dbd95a2cd`, `R/tree-1cc4de6049c8`; `run1574.sh <sha> <label> check`
  printed "T1205 check ok" for all three.
- Independent review (opus subagent): verdict pass. Finding 1: a load that runs warm-up binds and traces every rung of
  `bucket_ladder` (`_warm_denoise_buckets`, pipeline_minimax_h3.py:3523), so each added rung costs load time and trace
  memory there; the commit messages must say so (as 632e733c6260 does) and the note to sulphur too. Nits: simplify
  `_request_ladder`, two comments out of date, two test lines repeat others.
- device-lint answers 75 without `FASTH3_BLX04_REASON` (guard `harness/bin/fasth3-blx04-last-resort`): the chain must
  export a true reason. The guard also answers 75 while another FastH3 job is queued or running on blx04 or another
  owner's job waits: that is the one-at-a-time rule, the chain retries once a minute.
- The turn file `harness/bin/fasth3-blx04-turn` did not exist at 00:30 EST: nothing submitted (coordinator, 00:13 EST).

Exact next step:
1. Add the `FASTH3_BLX04_REASON` export to chain1574b.sh, tp-commit the three files, `tp-commit --check`.
2. Land worktree: add the warm-up sentence to both commit messages (+ cheap nits), rerun the test file, record hashes.
3. `ttp detach --check tt-project/state/runs/6012/qual1574.rc`; when done read `R/QUAL-1574.txt`, start VBench list
   through `fasth3-score --list R/vb-1574.list` detached.
4. Hand off `waiting` on `test -x tt-project/harness/bin/fasth3-blx04-turn` (light); next wake: `bash
   tt-project/t1574/go1574b.sh`, then wait on `tt-project/t1574/chain1574b.done`.

## Run 6012, state at 00:40 EST 12-09 (after the 5th compaction)

Done in this segment:
- Land worktree `../t1574-land` (clean, on origin/ltx-rt ba296b215de6, 26 added lines, 38 CPU tests pass):
  H1'' = d055588528e0da902f2de76c1c01aa3e19c5d538 (text rung 73728),
  H2'' = b74c99b425c9eec23d30210183ee685adbe74af4 (first-keyframe rung 75776, NOT to land).
  Both messages carry the warm-up sentence (review finding 1). Build key by full hash: f1d42f712847.
- Picture rows of the old-base clips (jobs 343, 351): R/QUAL-1574.txt, pairs R/pairs1574/ (40 files).
  Text 2b vs 2a: every line holds but background ratio_own on seed 43 (1.122 against 1.10; 0.995, 0.863 on 44, 42).
  First keyframe 2e vs 2d: flicker, pulse, fur detail frame 120 and background miss, all from seed 43:
  the arm clip cuts to a close-up of the rabbit from about frame 144 (tmp/first-s43-sheet.jpg), the
  as-served clip keeps the fixed camera. Different content, no blur or darkening (luma holds).
- Decisions: first-keyframe cell = MISS (gain 0.086 s under the 0.10 line and inside OFF's 0.312 s spread;
  four picture lines miss): no landing, no exact-head job; rows and pairs go to the coordinator.
  Text cell: gain 0.331 s passes; the seed-43 background row needs the spread arm (rungs 74752/76288).
- Chain at the tip rewritten: tt-project/t1574/chain1574b.sh arms b2 (tip as served), x1 (H1''),
  s2 (spread arm at the tip); bytes1574b.py pairs only the unchanged cells H1 vs tip.
  tp-commits 7ada43272fa2, 191c683fbfc4. Tree copies R/tree-ba296b215de6, R/tree-d055588528e0,
  R/tree-b74c99b425c9; `run1574.sh <sha> <label> check` ok for all three labels.
- VBench of the old-base clips: detached vb1574 (R/vb-1574.list, logs R/vb1574/), still running at 00:38 EST.
- Nothing of this task is in blx04's broker; nothing on exabox (00:13 EST update: exabox steps void).

## Exact next step
1. Wait for `test -x /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-blx04-turn` (absent at 00:38 EST).
2. From a worker run of task 1574: `bash tt-project/t1574/go1574b.sh` (project root). It starts chain1574b
   detached; wait on `test -e tt-project/t1574/chain1574b.done`.
3. Results wake (standard tier): R/RESULT-1574b.txt, R/BYTES-1574b.txt; time table with
   `T1574_OUT=<dir> T1574_OFF=flashon-b21574 T1574_H1=flashon-x1574t T1574_S=flashld-s1574b2`;
   picture rows x1 vs b2 with spread s2 (text clips only); VBench list through fasth3-score --list.
4. Text passes on the exact head: land branch must hold H1'' alone (reset the land branch to H1''),
   `ttp slop`, `ttp checks --target origin/ltx-rt`, `ttp push`, `ttp note "landed: <full sha> ..."`,
   `bin/fasth3-gap-row`, note to sulphur (rung, requests it serves, rows, the extra trace to warm),
   /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt per o635, `ttp obligation receipt o569`.
   Text misses: no landing; rows and pairs to the coordinator.

## Run 6012, state at 00:48 EST 12-09: chain at the tip started (coordinator update 00:37 EST)

- Update 00:37 EST: the turn file will never exist; device-lint's blx04 guard keeps the turn (75 while another FastH3
  job is there or another owner's job waits); retry a 75 every 5 minutes; text first; a yyz2 lane takes the rest once
  its READY marker is there (yyz2-d30u08 /mnt/raid/smarton/fasth3-d30u08/READY: absent at 00:40 EST).
- chain1574b started 00:39 EST: `ttp detach chain1574b` (run 6012; pid 932287; log tt-project/t1574/chain1574b.log,
  results chain1574b.results, done marker chain1574b.done). Arms b2 (tip as served), x1 (H1''), s2 (spread arm).
  At 00:42 EST it waited for its turn behind task 1584's job 361. tp-commits b56063fc20f5, 397b76daae1b.
- Readers as a detached job: `ttp detach post1574b` (tt-project/t1574/post1574b.sh, tp-commit c1ad964a0f6e).
  Stage A after x1's completed job, stage B after the chain: time1574.py, bytes1574b.py, qual1574.sh, fasth3-score
  --list, verdict1574.py with T1574_OUT=/home/smarton/fasth3/data/t1526/tip1574 T1574_OFF=flashon-b21574
  T1574_H1=flashon-x1574t T1574_S=flashld-s1574b2. Markers tip1574/STAGE-A.done, STAGE-B.done; log tip1574/post1574b.log.
- VBench of the old-base clips (vb1574 ended rc=0, 12 scored on yyz2-c31u02), three-seed means, arm / as served:
  text 2b/2a: subject 0.8696 / 0.8726 (under by 0.0030), background 0.9172 / 0.9123, imaging 0.6920 / 0.6822.
  first keyframe 2e/2d: subject 0.9567 / 0.9717, background 0.9701 / 0.9804, imaging 0.7851 / 0.7888 (seed 43:
  0.9298 / 0.9740, 0.9499 / 0.9789, 0.7793 / 0.7911): all three under.

## Exact next step
1. Wait: `test -e /home/smarton/fasth3/data/t1526/tip1574/STAGE-A.done` or the end of post1574b
   (`ttp detach --check tt-project/state/runs/6012/post1574b.rc`).
2. Read tip1574/TIME-1574.txt, QUAL-1574.txt, VERDICT-1574.txt, R/BYTES-1574b.txt; look at the pairs in
   tip1574/pairs1574/ (videos and crops must agree with a number before it is quoted).
3. Text passes (gain line at the tip; picture lines, a miss only inside the spread of s2 once stage B is there):
   land H1'' alone as step 4 of the section above. Else no landing; rows and pairs to the coordinator.

## Run 6039, state at 01:15 EST 12-09 (wake on the lanes updates of 00:55, 01:00 and 01:10 EST)

- No lane is READY (01:10 EST: yyz2-d30u08, yyz2-c21u08, yyz2-d26u08 have no READY file; checked by ssh, the
  marker is on the lane box, not on blx04). Nothing moved. o634 as restated (msg 4386): blx04 only for a job that can
  run nowhere else. x1 is the second arm of a pair whose first arm (b2, job 366, 01:01 EST) was measured on blx04, so
  it stays there, in turn (device-lint's guard), one job of at most 600 s. s2 (spread) pairs with b2 too.
- chain1574b (pid 932295) alive: b2 done (10 clips under flashon-b21574), x1 refused every 5 min while another FastH3
  job is there. post1574b (pid 1070828) alive, waits for x1's completed job, then writes tip1574/STAGE-A.done.
- post1574b.sh is committed in the root (c1ad964a0f6e); `tp-commit --check` lists nothing of t1574.
- ltx-rt moved to 6277c21c0798 (test-only: test_policy_minimax_h3.py). Land worktree ../t1574-land now holds the text
  commit alone on that tip: 6b6766eff046424396da4225a401138de27e2848 (3+1 code lines, 6+3 test lines; 38 CPU tests
  pass; `git diff d055588528e0 6b6766eff046 -- . ':!models/tt_dit/tests'` is empty, so the device rows of x1 on
  d055588528e0 are rows of the code to be pushed). First-keyframe commit kept as local branch
  `t1574-h2-first-keyframe` (b74c99b425c9), not to land.
- Cells: 2c = x1 at the exact head (floor flag picks the same blocks, CPU check); 2f not rendered (cell missed; equals
  2e in programs by the same CPU check).

## Exact next step
1. Wait: tip1574/STAGE-A.done (or STAGE-B.done, or post1574b gone).
2. Read R/tip1574/TIME-1574.txt, QUAL-1574.txt, VERDICT-1574.txt, R/BYTES-1574b.txt (R=/home/smarton/fasth3/data/t1526);
   look at one sheet per seed from tip1574/pairs1574/ before quoting a picture number.
3. Text passes (gain >= 0.30 s at the tip; picture lines hold, a miss counts only if outside s2's spread, which needs
   STAGE-B): in ../t1574-land `git fetch origin ltx-rt && git rebase origin/ltx-rt` if the tip moved (say what the
   tip's commits touch), `ttp slop --diff origin/ltx-rt..HEAD`, `ttp push --detach --land`, hand off waiting on its
   retry_when. After the push: `ttp note "landed: <full sha> ..."`, `bin/fasth3-gap-row`, note to sulphur (rung 73728,
   serves Flash 10 s text requests 768x1344 and 1344x768 up to its token cap, one more trace to warm, rows),
   /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt (o635), `ttp obligation receipt o569`.
   Text misses: no landing; rows and pairs to the coordinator.
4. A lane READY before s2 has run: s2 may stay on blx04 (pairs with b2 by bytes) only in turn; do not add jobs there.

## Run 6057, state at 01:50 EST 12-09 (hand-off: done, nothing landed, continue follow-up)

Tables at the tip (ltx-rt ba296b215de6, blx04 jobs 366 and 371, one box): /home/smarton/fasth3/data/t1526/tip1574/
- Text, 2c ON 73728 (`flashon-x1574t`) against 2a OFF 76800 (`flashon-b21574`): 14.341 against 14.726 s a call,
  0.385 s under, line 0.30: PASS (host load1 44-66). Steady forward 2.04 against 2.11.
- Picture lines: all hold but one. BGSTAB ratio_own per seed 1.119, 0.825, 1.125 (mean 1.023) against my own line
  of RULE-port-add-1574 (1.10 on every seed): MISS on seeds 44 and 43. Mean line of RULE-port-add-1526 (1.10 on the
  mean, no seed over 1.3) would hold. First pass PSNR 19 dB: ON and OFF are two samples of the prompt.
  By eye (crop sheets s43 centre, s44 ground): equally sharp, nothing in ON that OFF lacks.
- The rule's TOLERATED MISS / MISS BEYOND THE SPREAD needs the spread arm DENSE2 (`flashld-s1574b2`, s2): not run
  yet, chain1574b still waits for blx04's turn (one FastH3 job at a time there).
- VBench at the tip: not scored. yyz2-c31u02 does not answer (rc 255), yyz2-d30u08 has no parity clip. My retry
  job vb1574tip was stopped; stage B of post1574b scores the same list again.
- UNCHANGED: R/BYTES-1574b.txt is 4 of 4 SAME; copied to tip1574/BYTES-1574.txt, where verdict1574.py reads it.
- First keyframe: no landing (old base: 0.086 s against line 0.10, VBench under). 2f never rendered.
- Land branch rebased onto origin/ltx-rt c86b8d40dded: head aad77ef5d77627d75a595d3c5709ead70a8e6a4b
  (was 6b6766eff046), 38 CPU tests pass on it. Not pushed.
- Still running, detached: chain1574b (pid 932295) and post1574b (pid 1070828). They submit s2 once (at most 600 s,
  blx04 in turn) and write tip1574/STAGE-B.done with the final TIME, QUAL and VERDICT tables.

## Exact next step (the continue follow-up)

1. Wait for `test -e /home/smarton/fasth3/data/t1526/tip1574/STAGE-B.done`.
2. Read tip1574/VERDICT-1574.txt, QUAL-1574.txt (bgstab of DENSE2 against OFF per seed) and the VBench rows.
3. Text lands only if the bgstab miss is a TOLERATED MISS, or a MISS BEYOND THE SPREAD that meets its three
   conditions (no swim, pairs clean, within 3x the spread), and VBench means are not under OFF's beyond the spread.
   Then in ../t1574-land: `git fetch origin ltx-rt && git rebase origin/ltx-rt`, `ttp slop --diff origin/ltx-rt..HEAD`,
   `ttp push --detach --land`, `ttp note "landed: <full sha> ..."`, `bin/fasth3-gap-row`, the note to sulphur,
   `/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt`, `ttp obligation receipt o569`.
4. Else: no landing; the rows and pairs (tip1574/pairs1574/) are with the coordinator.

## Run 6068, state at 02:05 EST 12-09 (the continue hop)

- Coordinator update 01:58 EST: land the text rung now under the standing rule of message id 3135 (a small
  commit a revert undoes; the per-seed background line 1.12 / 0.83 / 1.13 against 1.10 is told as a miss, not
  rewritten). After the landing: the spread arm and VBench at the tip; a miss on either gets a revert commit and
  a `ROWS` line. First keyframe 75776 stays out.
- Land head: t1574-land rebased on origin/ltx-rt deb2f7ef46dd, commit 6922546cce577d660645746e0c2615bc3dc90017
  (same tree as 3c5050e69e21; message amended with the tip numbers and the background miss). 38 CPU tests pass
  ($TTP_RUN_DIR/out/clip-1.log); the new test fails on the base pipeline file (`-k test_a_ladder_gains`:
  "At index 19 diff: 76800 != 73728"). Review lane (opus, tt-ponytail-review): pass, no block or should-fix.
  Its note: the rung matters only on the bucket ladder (MINIMAX_H3_DYNAMIC_LENGTH=0, what our jobs and serving run).
- `ttp push --land` is refused without a passed review record; plain `ttp push` needs `ttp checks` passed on the
  commit. `ttp checks --target origin/ltx-rt --detach` started 02:00 EST from t1574-land:
  probe `ttp checks --result /home/smarton/fasth3/tt-metal/tt-project/state/runs/6068`. Then in t1574-land:
  `ttp push --detach`.
- Spread arm `flashld-s1574b2` ran on blx04 as job 377 at 01:49 EST (bytes 4 of 4 SAME). Stage B (post1574b,
  pid 1070828) measures its pairs, then the verdict; marker tip1574/STAGE-B.done.
- VBench at the tip, 6 clips scored on yyz2-c31u02 through fasth3-score (tip1574/vb1574/*.log), OFF b21574 against
  ON x1574t, three-seed means: subject_consistency 0.8728 / 0.8696 (ON 0.0032 under), background_consistency
  0.9136 / 0.9143, imaging_quality 0.6824 / 0.6919. Per seed subject: 0.8406/0.8396, 0.9168/0.9171, 0.8611/0.8520.
  The subject line is read against the spread once DENSE2's clips are scored.
- `fasth3-gap-row`: its 12 rows are the Sol 8-forward table's (none is Flash's, none owned by 1574): not run.

## Run 6068, final state at 02:22 EST 12-09 (hand-off: done, text rung landed)

- Landed: 6922546cce577d660645746e0c2615bc3dc90017 on origin/ltx-rt at 02:08 EST 12-09 (plain `ttp push --detach`
  from worktree t1574-land after `ttp checks --target origin/ltx-rt` passed 4 of 4; `--land` is refused without a
  review record). The tip is now a29b7b89691c (task 1561's), a child of it. `landed:` note posted 02:09 EST.
- Stage B done 02:14 EST (STAGE-B.done). Spread arm DENSE2 = flashld-s1574b2 (blx04 job 377; text bucket 74752,
  first keyframe 76288). bgstab ratio_own by seed (44, 42, 43):
  ON 73728: 1.119, 0.825, 1.125 (mean 1.023), no seed outside the sheet's rule;
  DENSE2 text: 1.076 (outside the sheet's rule on static share), 0.807, 1.065 (mean 0.983);
  DENSE2 first keyframe: 1.054, 1.163, 1.185 (mean 1.134).
  Row-mean spread 0.017; ON's misses over 1.10 are 0.019 and 0.025: beyond the spread, within 3 times it (0.051).
- VBench three-seed means OFF / ON / DENSE2 (text): subject 0.8728 / 0.8696 / 0.8882 (ON 0.0032 under, tolerated:
  spread 0.0154); background 0.9136 / 0.9143 / 0.9111; imaging 0.6824 / 0.6919 / 0.6732.
- verdict1574.py (stage B) writes `text: NO LANDING (bgstab)`: its NEVER list never tolerates the per-seed line. The
  landing is the coordinator's go-ahead of 01:58 EST under message id 3135; the miss is told, the line not rewritten.
- No revert. Done after the landing: ROWS note 02:17 EST; note to sulphur (outbox number 8, 3faed061bd2b921a);
  serve file /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt (off-key line, commit list, told-miss line);
  receipt on o569 with milestone flash-10s-text-rung-73728, progress on o639; a dated block at the end of
  /home/smarton/fasth3/private/flash/timings/GAP-after-landings.txt. `bin/fasth3-gap-row` not run: its rows are the
  Sol 8-forward table's, none is Flash's.
- Not done: 2f never rendered; first-keyframe rung 75776 not landed (0.086 s against 0.10); portrait 768x1344 not
  rendered at the rung (same token count).

## Exact next step

None for this task. Open cuts on the 10 s text cell (14.34 against the author's 13.54): see the hand-off.
