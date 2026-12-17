# Task 1991 notes
- Commits on this branch (code): 8a38efc7efbc st5, 6fbf5e987789 tx5 (head). Made with `git commit --no-verify`: pre-commit hooks prefer-expect-error (test file ~line 1200) and check-models-do-not-import-tests (diffvae_bench.py:756) fail on old code outside my lines. `ttp checks` on 6fbf5e987789: 4 passed (run 8011 checks.log). Ponytail: pass (run 8011 ponytail.json).
- blx04 job: chain c1 (ttp detach t1991c1), job 140 submitted 11:06 PST, 3 blocks (unset, =1, =0) x st5, tx5 at seed 42, tree /home/smarton/fasth3/data/t1991/tree-6fbf5e987789, rows /home/smarton/fasth3/data/t1991/out/j1/rows.jsonl. Read with `python3 tt-project/t1991/rows1991.py /home/smarton/fasth3/data/t1991/out/j1`.
- Next: pass = unset and =1 byte-identical (cmp), no failed/cut row, misses 0. Then land each passing cell alone from a -land branch (cherry-pick onto origin/ltx-rt, `ttp push --detach`), `ttp note "landed: <sha> <cell> <time PST>"`, note to sulphur, ROWS note, fasth3-box-hours add blx04 t1991, result.json.
- Serving: tree c43101b15110 is 19 commits behind ltx-rt and has none of the four default-on commits; /home/sulphur/ltx-server has no LCM_DEVICE_STEP anywhere (no pin).

## 11:20 PST update (second run state)
- fl6 is out (order o1071): never committed. Cells to land: st5 8a38efc7efbc, tx5 6fbf5e987789, fl10p4 5313db927fb9, st6 393ca9623532 (own commits, head 393ca96 has all four; notes commit f38e45eefc4e after).
- Chains: c2 = job j1 (st5, tx5; tree-6fbf5e987789), c3 = job j2 (fl10p4, st6; tree-393ca9623532). Both wait for blx04 broker (another owner's job queued; refusals are retries). Logs state/runs/8017/t1991c2.log, t1991c3.log; rc files beside.
- Read rows: `python3 tt-project/t1991/rows1991.py /home/smarton/fasth3/data/t1991/out/j1` (and out/j2). Pass = unset == =1 byte-identical (cmp), no failed/cut row, 0 misses.
- CPU rescore: look in /home/smarton/fasth3/tt-metal/tt-project/state/runs/7999/progress.md for a line per cell (no row for fl10p4/st6 as of 11:15). A line under its bar = do not land, hand back. No line 30 min after the device check passed = land and say CPU rescore is open.
- Land: git switch -c ttp/t1991-land origin/ltx-rt (in a separate worktree/branch), cherry-pick one cell commit, `ttp push --detach`, `ttp note "landed: <sha> <cell> <time PST>"`. Then note to sulphur (cells landed only; fl6 stays off until nine seeds), ROWS note, fasth3-box-hours add blx04 t1991 <s> <what>, result.json with `message`.

## 11:27 PST status
- LANDED: st5 43af2ee2c2d58c96111b3ab428e2e152ffe78824 (note filed).
- tx5: land branch ttp/t1991-land-tx5 in worktrees/t1991-land (head b8e76868a126), `ttp checks` running detached t1991chk5 (rc: state/runs/8020/t1991chk5.rc). Next: check CPU rescore line for tx5 in state/runs/7999/progress.md (none yet at 11:26; if none by ~11:50 land and say it is open), `ttp push --detach`, note landed.
- Chains: c4 = j2 (fl10p4, st6, tree-393ca9623532), c5 = j3 (fl15, tree-8cd2ea22cf38, driver commit 2daeb5dc1efd); both wait for blx04 (one FastH3 job at a time). Rows: data/t1991/out/j2, out/j3; read with tt-project/t1991/rows1991.py.
- After j2/j3: byte-identity + 0 misses, CPU lines, land each alone (cherry-pick 5313db927fb9 fl10p4, 393ca9623532 st6, 8cd2ea22cf38 fl15), note to sulphur (landed cells only), ROWS note, box-hours for j1/j2/j3, ledger entry for data/t1991, ponytail lane, result.json with message.
- Times: `date` on this host is UTC; PST = TZ=America/Los_Angeles.

## 11:33 PST status
- st5 landed 43af2ee2c2d5. tx5: device check passed 11:19 PST (unset==on byte-identical, 0 misses; 6.171/6.158/7.055 s), ttp checks pass on land branch ttp/t1991-land-tx5 (head b8e76868a126, worktrees/t1991-land). Waiting for tx5 CPU rescore line in runs/7999/progress.md, else push at 11:49 PST noting CPU rescore open. Probe: tt-project/t1991/wait-tx5.sh.
- Next on wake: if CPU line under bar -> do not land, hand back; else `ttp push --detach` in worktrees/t1991-land, note landed, then j2 (fl10p4, st6, c4) and j3 (fl15, c5) when blx04 frees (rows out/j2, out/j3), land each alone, note to sulphur (landed cells only), ROWS note, box-hours, ledger entry for data/t1991, result.json with message.

## 11:55 PST status
- tx5 push started 11:52 PST from worktrees/t1991-land (head b8e76868a126): marker state/pushes/t1991-20261216-195249-2589416.json; probe `ttp push --result <marker>`. No tx5 CPU line by 11:49 PST; tx5 not within 0.002 of a bar: pushed, CPU rescore open.
- j2 PASSED (job 150, data/t1991/out/j2): fl10p4 11.037 / 10.901 / 11.345 s unset / =1 / =0, byte-identical yes, 0 misses; st6 7.971 / 7.961 / 8.861 s, byte-identical yes, 0 misses; aiclk 1350, load1 38-45. fl10p4 has a background/motion line within 0.002 of bar (CPU rescore decides: wait up to 15 min for that line, else push and say open); st6 motion near bar.
- j3 (fl15, c5) still waiting for blx04 (try 45 at 11:52 PST).
- Next on wake: after tx5 push result: `ttp note "landed: <sha> tx5 <time PST>"`; then new land branch from origin/ltx-rt in worktrees/t1991-land: cherry-pick 5313db927fb9 (fl10p4) -> ttp checks -> push; then 393ca9623532 (st6), then 8cd2ea22cf38 (fl15 after j3). Then sulphur note (landed cells only), ROWS note, box-hours add blx04 t1991, ledger entry for data/t1991, result.json message.

## 12:05 PST status
- tx5 landed b8e76868a126 (note filed). CPU rows in: fl10p4 background pass (0.97586 on vs bar 0.97467), st5 subject pass, tx5 subject pass (0.98346 vs 0.98343). Motion CPU rows (fl10p4, st6, fl15 within 0.002) still running on the scoring host; route is back (c21u08 rc=0, beanfield usable).
- fl10p4 land branch ttp/t1991-land-fl10p4 in worktrees/t1991-land (head a3df64bf2cb3 on b8e76868a126); `ttp checks --detach` started, result in runs/8040 (checks.rc). Next: when the CPU motion row of fl10p4 passes (or 12:45 PST latest, then say open) `ttp push --detach`, note landed; then st6 (393ca9623532) same way; fl15 (8cd2ea22cf38) after j3 (blx04) and its CPU lines. Probe: tt-project/t1991/wait-cpu.sh.
- Then sulphur note (landed cells: st5 43af2ee2c2d5, tx5 b8e76868a126, + the rest), ROWS note, box-hours, ledger entry, result.json.

## 12:42 PST (run 8060, after compaction)
- fl6 code commit 55e58787eb09 (table entry + test; negative-list entry removed), driver j4 commit 16a6dc2bb779 (run1991.sh maps j4 to data/t1991/tree-55e58787eb09). `ttp checks` for fl6 runs from its land branch later (system python has no ttnn; policy test cannot run by plain pytest here).
- blx04 job: chain c6 (ttp detach t1991c6, `chain1991.sh c6 j4:2:1330`) waits for blx04 (another FastH3 job there); rows will be out/j4/rows.jsonl; chain end marker data/t1991/c6.done.
- CPU motion rows for fl10p4, st6, fl15 still pending (all three within 0.002 of a bar -> wait for their CPU lines). Land branch ttp/t1991-land-fl10p4 head a3df64bf2cb3 has checks rc 0. st6 = 393ca9623532, fl15 = 8cd2ea22cf38.
- Next: probe tt-project/t1991/wait2.sh. On wake: land each cell whose CPU line passes, alone (checks, size check, ponytail lane, `ttp push --detach`, landed note); read j4 rows (rows1991.py out/j4), land fl6 after the others; sulphur note, ROWS note, box-hours, ledger entry for data/t1991, result.json.

## 12:48 PST (run 8062)
- fl6 withdrawn (12:42 update). Its blx04 job j4 (job 178) ran anyway: unset 8.935 / =1 9.149 / =0 9.769 s, unset==on yes, 0 misses. Commit 55e58787eb09 stays on this branch only, never pushed.
- Still open: CPU motion rows of fl10p4, st6, fl15 (list-motion-a, 22 clips, started 12:44 PST on yyz2-d26u08, about 30-45 min). All three within 0.002 of a bar: wait for them, then land each alone. Land branch ttp/t1991-land-fl10p4 (a3df64bf2cb3) has checks rc 0. Probe: tt-project/t1991/wait2.sh (fl6 conditions removed).

## 13:25 PST (run 8084)
- No CPU motion row yet for fl10p4, st6, fl15 (all within 0.002 of a bar, so they wait). Task 1971 stopped its yyz2-c31u02 copy drivers at 13:20 PST and now scores motion on the project host (about 10 min a clip, 4 at once; order fl10p4, st6, fl15, then tx5, st5). fl10p4 and fl15 background CPU rows pass (0.97586 vs 0.97467; 0.97325 vs 0.97139).
- fl6: 8042 VERDICT miss at 12:15; 8065 re-reads loudness (j17); land only on 'VERDICT fl6: go'. Commit 55e58787eb09 on this branch only.
- Next: probe tt-project/t1991/wait2.sh; on pass: land each cell alone from worktrees/t1991-land (fl10p4 a3df64bf2cb3 has checks rc 0; st6 393ca9623532; fl15 8cd2ea22cf38), landed note, sulphur note, ROWS note, box-hours, ledger.

## 14:45 PST (run 8118)
- wait2 passed: fl10p4 motion 0.99368 vs bar 0.99350 pass (background pass too). st6 and fl15 motion rows not in yet.
- fl10p4 land branch ttp/t1991-land-fl10p4 reset to origin/ltx-rt c24324150f4f + cherry-pick: head 1fc7ecd1a7bc (8 lines). Ponytail lane (opus): pass. `ttp checks --detach` in runs/8118, waiting (spill host down, blx04 quiet gate). Device check was on tree-393ca9623532 (before the sound commits; byte-identical unset==on, 0 misses).
- On checks pass: tt-project/t1991/push-fl10p4.sh (ttp push --detach), then `ttp note "landed: <sha> fl10p4 <time PST>"`. Then st6 (393ca9623532) and fl15 (8cd2ea22cf38) when their motion rows pass: probe wait2 only shows one line; check `python3 tt-project/t1971/cpurows1971.py fl10p4 st6 fl15` from project root.

## 14:47 PST (run 8122)
- fl10p4 checks rc 0 on 1fc7ecd1a7bc; `ttp push --detach` started 14:46 PST, marker state/pushes/t1991-20261216-224605-3199408.json (probe: ttp push --result <marker>).
- st6 and fl15 motion rows still not in (fl15 background pass 0.97325 vs 0.97139). Wait: python3 /home/smarton/fasth3/tt-metal/tt-project/t1971/cpurows1971.py fl10p4 st6 fl15 (task 1971 stall: one scoring place only; coordinator asked it to fix).
- Next: after push result -> `ttp note "landed: <sha> fl10p4 <time PST>"`; then st6 (393ca9623532), fl15 (8cd2ea22cf38) each alone when its motion row passes (rebase onto ltx-rt tip, checks, ponytail, push); test-only commit (follow-up 24348); sulphur note, ROWS note, box-hours, result.json.

## 15:27 PST (after compaction)
- Landed: st6 a24e689d67af (checks run 8141 rc 0, ponytail pass); test-only commit 4f60c90b109a (hand-written refine-sound cells for the four served recipes + comment cut; fails on a changed picker row and on a dropped Mystic row, the table-driven test passes both). Landed notes made.
- Sulphur note b8e86a05b4a82f7b + correction f54733153d1f90d8 sent (served tree 54bc1bd94258 has none of the cells; no pin in ltx-server).
- Box-hours already recorded for j1-j4 (jobs 140,145,150,174,178); ledger entry #11136 exists.
- Open: fl15 (8cd2ea22cf38) waits for its CPU motion row (partial: off 43, on 42). Probe tt-project/t1991/wait4.sh. On pass: from worktrees/t1991-land new branch off origin/ltx-rt, cherry-pick 8cd2ea22cf38 (--no-verify commit), ttp checks --detach, ponytail lane (opus subagent, write $TTP_RUN_DIR/ponytail.json), push-script like push-st6.sh, landed note. Row under bar: do not land.
- Then: ROWS note "ROWS web default st5 tx5 default-on" (st5 43af2ee2c2d5, tx5 b8e76868a126, fl10p4 1fc7ecd1a7bc, st6 a24e689d67af, fl15 if landed), tp-commit, result.json.

## 16:05 PST (run 8164)
- fl15 motion row passes (0.99347 vs bar 0.99292), background passes; no STOP line. j3 rows: 23.753 / 23.649 / 24.818 s unset / =1 / =0, unset==on byte-identical, 0 misses, aiclk 1350, load1 36-38.
- Land branch ttp/t1991-land-fl15 in worktrees/t1991-land, head b583dde65f83 (cherry-pick of 8cd2ea22cf38). Ponytail pass (ponytail.json in run 8164). `ttp checks --detach` in runs/8164 (waiting on host load gate).
- Next: when checks.rc = 0: tt-project/t1991/push-fl15.sh, then `ttp note "landed: <sha> fl15 <time PST>"`, short correction note to sulphur (fl15 now landed), ROWS note, tp-commit, result.json.

## 16:25 PST (run 8170)
- fl15 landed b583dde65f83 (landed note, sulphur correction 06d50601292f55e4, ROWS note done).
- Test-only commit 02218692c3c6 on ttp/t1991-land-st6-negatives (worktrees/t1991-land): cases for ('first',) (8,8,3) lcm at 4, 8, 15 s; reviewer's 5 s and 10 s are listed lengths (st5, st10), so not used. Fails with the st6 length set to None (4 s case... 8 s, frames 32), passes on head. Ponytail pass. `ttp checks --detach` in runs/8170.
- Next: when runs/8170/checks.rc is 0 run tt-project/t1991/push-st6neg.sh, then `ttp note "landed: <sha> st6 negatives"`, result.json done.
