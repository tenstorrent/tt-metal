# Task #1297 notes (read this file alone after a compact or at a wake)

State at 00:30 PST 12-04 (run 4713, hand-off `waiting`):
- Head to push: 915bba64fe7aa8ecbfde35b57b81a3bbc74fa57b on d929be7e91de (= origin/ltx-rt then). Worktree
  tt-project/worktrees/t1297, branch ttp/t1297-fix-modules-serving-adds-or-drops-in-a-t. Never pushed. +238 lines.
- Done on that head: host tests 14 passed 2 skipped (4 new ids fail on d929be7e91de with KeyError residency.py:82),
  `ttp checks --target origin/ltx-rt` 4 passed (run 4713 checks.log), ponytail lane pass (run 4713 ponytail.json;
  one note: `_descendants` in the device test repeats Module._all_modules(), left as is), CPU check with sulphur's
  refill call (probe_refill.py: 4 passed), h3-host-tests.sh comment (harness e2a780b1).
- Notes: S0 to sulphur 46534147d0356ca9; their answer c3dc6e4911d72e1d (S4 goes as `ttp note --reply` to it);
  hold question to sulphur 1534d407c4430505. Change ledger entry 7258 (data/t1297). Obligation o490, milestone
  task-switch-fix-pushed.
- Device: wrapper `go1297.sh 915bba64fe7a` runs detached since 00:17 PST (run 4713 go1297.log/.rc): chains
  c1297seq (plan seq, ltx-server 9c22d25fa), c1297tree (plan tree, the head's two device tests), c1297refill (plan
  refill, ltx-server 92c215187; only after seq ended 0). Each chain: <name>.log, .results, .state, .done (exit
  code) here; go1297.done last. Task cap 4 jobs. At 00:24 PST the submit was refused by sulphur's hold
  blx04.test-hold (task 8534, expires 05:19 PST 12-04); the chain retries every 60 s. No job id yet.

State at 01:27 PST 12-04 (run 4723):
- Head run passed on 915bba64fe7a (tree copy data/t1297/tree-915bba64fe7a equals the head): blx04 job 604 (plan seq,
  serving's calls from ltx-server 9c22d25fa) 6 clips, all 5 pairs bit-equal (rows-seq.txt); job 606 (plan tree) both
  device tests passed (task switch with the tower dropped; weights switch). Job 609 (plan refill, ltx-server
  92c215187) queued since 01:14 PST behind Quad's 607 and sulphur's 608.
- Push: `ttp push --detach` from the task branch at 01:25 PST, marker
  tt-project/state/pushes/t1297-20261204-092522-3230280.json. After it: steps 3-4 below (landed note, receipt o490,
  `ttp note --reply c3dc6e4911d72e1d`), refill rows when job 609 ends:
  `rows1297.py t1297:refill/v1t-ref-1 t1297:seq/v1t-freshref-1 t1297:refill/v1t-taskback-1 t1297:refill/v1t-fresh-1`.

State at 01:40 PST 12-04 (run 4723, hand-off done):
- Landed: origin/ltx-rt = 915bba64fe7aa8ecbfde35b57b81a3bbc74fa57b, `ttp push` exit 0 at 01:27 PST 12-04. Landed note sent,
  receipt on o490 (milestone task-switch-fix-pushed), reply to sulphur's c3dc6e4911d72e1d filed as 23000da0c35551d8.
- Left running: go1297.sh's last chain (blx04 job 609, plan refill) and `ttp detach refill-report`
  (tt-project/t1297/refill-report.sh, rc file state/runs/4723/refill-report.rc): when go1297.done appears it makes the
  refill rows (data/t1297/out/refill/rows-refill.txt), sends sulphur a second reply and writes refill-report.sent; it
  exits 1 when the rows are missing or differ, or the reply is refused (text kept in out/refill/refill-report.txt).
  A wake for that: read the last 20 lines and first error line of /var/log/tt-device-broker/*_609.log before naming a cause.

One line (TS-L): a module with no entry gets one because the table is filled again from the pipeline's current
modules by the build's rules: a new module (the ref2v video encoder, an audio encoder built later) gets a new
entry, a replacement (an assigned transformer, a rebuilt vision tower) takes the place of the one it replaces; no
old module stays as a key or in `evicts`.

Next step when go1297.done exists:
1. `cat go1297.done; tail -n 5 c1297*.results`. A failed job: quote its last 20 log lines and first error line
   (/var/log/tt-device-broker/*_<id>.log) before naming a cause. Records per job under
   /home/smarton/fasth3/data/t1297/out/<seq|tree|refill>/: setup.jsonl, switches.jsonl, renders.jsonl, *.done.
2. Rows (CPU, through fasth3-cpu):
   `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t1297/rows1297.py \
     t1297:seq/v1tm025-swapped-1 t1290:fin/v1tm025-fresh-1  t1297:seq/v1t-back-1 t1297:seq/v1t-fresh-1 \
     t1297:seq/v1t-ref-1 t1297:seq/v1t-freshref-1  t1297:seq/v1t-taskback-1 t1297:seq/v1t-fresh-1 \
     t1297:seq/v1t-fresh-1 t1290:s4a/v1t-fresh-1  t1297:refill/v1t-ref-1 t1297:seq/v1t-freshref-1 \
     t1297:refill/v1t-taskback-1 t1297:refill/v1t-fresh-1`
   The Mystic twin is 1290's clip (built with 1290's ladder): if seq/v1t-fresh-1 differs from t1290:s4a/v1t-fresh-1
   and a job is left, run `chain1297.sh c1297mystic mystic mystic 915bba64fe7a 1` for a fresh v1tm025 clip of my
   build. A difference is a finding, named first. The tree test covers the dropped-tower case on the device.
3. Land (only with both switches run on 915bba64fe7a): if origin/ltx-rt is still d929be7e91de, land the exact
   head (`git branch <branch>-land 915bba64fe7a`, `ttp push --detach` from it as land1290.sh in ../t1290 does);
   if it moved by commits touching neither pipeline_minimax_h3.py nor the test file, the run stands (cherry-pick
   onto the tip, rerun `ttp checks --target origin/ltx-rt`). Size check `git diff --numstat origin/ltx-rt...HEAD`.
   Then `ttp note "landed: <sha> ..."`, `ttp obligation receipt o490 "<evidence>" --milestone task-switch-fix-pushed`,
   `ttp note --reply c3dc6e4911d72e1d "<commit, the one line, the rows, whether run with their refill> [Authored by AI]"`.
4. result.json `message`: TS-P, TS-L, TS-D, TS-T, TS-V, TS-N, TS-X lines first, no time figures; cells:
   note-sulphur, fix, host-tests, device-test, head-run, landed. TS-X: the reference request is the ex4 start
   picture as its one reference at 6 forwards (serving's sheet cut and its own reference step count are not
   mirrored); refill on device or CPU only; 5 s clips at 1344x768, seed 44.
