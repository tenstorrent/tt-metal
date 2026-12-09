# Task 1551 notes (scoring and CPU hosts after the Beanfield withdrawal)

State at 19:24 EST 12-08 (run 5888, after the 3rd compaction).

## Done
- Survey note `FIRST: hosts` written about 19:15 EST.
- Coordinator update of 19:17 EST (acked): yyz2-c31u02 counts as usable for CPU-only work; stage push-check
  overflow and VBench scoring there, ahead of the wait for yyz2-d30u08.
- c31u02 read (look files here: look-yyz2-c31u02.txt 19:13 EST, look2-yyz2-c31u02.txt 19:18 EST):
  64 CPUs, load 2.8, 490 G memory free, 774 G free on /mnt/raid, weka on cores 1 and 2, no FastH3 folders,
  no outage or pause in `ttp machines status`, ssh answers. `delivery.checks_spill_hosts` = ["yyz2-c31u02"].
- New fact: since 19:11 EST Quad's row for c31u02 reads `busy` (Quad task 15422, 24 h reliability soak,
  until 19:11 EST 12-09). Quad's soak spec says CPU-only check shards there do not block it.

## Open problem
Both tools refuse a host whose Quad row is not exactly `free`:
- `fasth3-checks-spill-pre` (line ~78) and so `fasth3-checks-stage` sends nothing;
- `fasth3-score-bean` `quad_ok()` so the route is not usable and copies with leave=True stop.
The coordinator's decision needs a recorded per-host CPU-only allowance in both tools, or the wait.

## Nothing changed on any box yet
bean-off still in place; no ledger entry, no FYI notes, no staging started.

## Exact next step
1. `ttp note` the line `c31u02: usable for CPU-only work` with the evidence and the busy row.
2. Settle the gate (smallest allowance in both tools, with their tests), then:
   ledger entries, FYI notes to Quad, tt-buddy, sulphur; `ttp detach` fasth3-checks-stage yyz2-c31u02;
   scoring chain (stage, parity clip, parity file, bean-off removed).
3. Hand-off with HOSTS / SCORING / CHECKS-OVERFLOW lines.

## 19:29 EST 12-08 (after compaction 4)

Gate analysis for yyz2-c31u02 while Quad's soak 15422 runs there (to 19:11 EST 12-09):
- scoring: only `quad_ok()` in bin/fasth3-score-bean refuses (Quad's row reads busy); the on-host guard
  already exempts processes under /mnt/raid/smarton/ (Quad's soak), and `free_cpus()` keeps scoring off
  weka's 0-3,32-35 and off the CPU list of any pinned process of ours (task 1536's render).
- checks overflow: three refusals: spill-pre's Quad-row rule, spill-pre's tt-buddy-row rule, and
  fasth3-checks-wrap's `busy()` (cgroup tray-reliability, a traytest- path, a chip open).

Design (the coordinator's decision of 19:15 EST: c31u02 counts as usable for CPU-only work while Quad's
row reads no for the tray repair):
- A. DONE in the harness tree, uncommitted: bin/fasth3_cpu_only.py + bin/fasth3-boxes-cpu-only.txt
  (yyz2-c31u02 until 2026-12-15). `row_ok(alias, what)`: the decision when Quad's `what` is Quad's own
  run (`#<task>`) or the repair, "" for a loan, a customer, a serving worker.
- B. DONE, uncommitted: `quad_ok()` in bin/fasth3-score-bean asks it.
- C. open: bin/fasth3-checks-spill-pre (Quad row, tt-buddy row) asks it.
- D. open: bin/fasth3-checks-wrap with `<stage>/cpu-only` on the box lets Quad's soak processes pass.

Next, in order: run bin/tests/test_fasth3_score_bean.py, add a test, commit in the harness repo by path
(never project.json); FYI notes to Quad, tt-buddy, sulphur; ledger entry; save bean-off to
tt-project/t1551/bean-off.was and remove it (the stage refuses while it exists; the route stays shut by
the missing parity file); detached chain tt-project/t1551/chain1551.sh (stage -> parity clip -> parity
file -> up --fresh; markers in /home/smarton/fasth3/data/t1551/); then C and D and the checks stage.

## 19:31 EST 12-08: scoring chain started (an earlier copy of this note said 19:45; the chain log says 19:31)
- Harness commit 5b79c670: bin/fasth3_cpu_only.py, bin/fasth3-boxes-cpu-only.txt, `quad_ok()` asks it, test added (8 pass).
- FYI notes queued to Quad (9813317d278ac67c) and tt-buddy (975177e268793b18). Ledger entry #8345 on yyz2-c31u02
  (undo: `ssh yyz2-c31u02 'rm -rf /mnt/raid/smarton/fasth3-score'`, expires 2026-12-15).
- Chain: `ttp detach chain1551 ... bash tt-project/t1551/chain1551.sh yyz2-c31u02` at 19:31 EST.
  Log /home/smarton/fasth3/data/t1551/chain.log; markers DONE / FAILED there; rc file
  tt-project/state/runs/5888/chain1551.rc. It saves and removes bean-off (the tool's stage refuses while it
  exists), stages, runs the parity clip, writes state/fasth3-score/bean-parity.yyz2-c31u02 when all three
  dimensions are within 0.0005, reads `fasth3-score-bean up --fresh`. A failure puts bean-off back.
- Next: checks overflow gates C (spill-pre) and D (wrap + stage's cpu-only file), tests, checks stage.

## 19:42 EST 12-08 (after compaction 6): state
Done since the last note:
- C and D are done: harness commit 4da684d7 (fasth3-checks-spill-pre, fasth3-checks-wrap, fasth3-checks-stage
  writes `<stage>/cpu-only`, fasth3_cpu_only.py --mark; 22 tests pass in test_fasth3_checks_spill.py and
  test_fasth3_score_bean.py).
- Scoring: chain1551 staged /mnt/raid/smarton/fasth3-score on yyz2-c31u02 at 19:37 EST (STAGE_OK, ledger #8345);
  the parity clip run started then (about 6 min). Markers: /home/smarton/fasth3/data/t1551/DONE or FAILED,
  parity.yyz2-c31u02.json, route.json; rc file tt-project/state/runs/5888/chain1551.rc.
- Checks overflow: `fasth3-checks-spill-pre --box yyz2-c31u02` reads "may take a checks run" (19:37 EST);
  ledger #8347 for /mnt/raid/smarton/fasth3-checks; the stage runs detached as stage-checks1551 since 19:41 EST
  (log and rc in tt-project/state/runs/5888/stage-checks1551.{log,rc}; it ends with STAGE_OK or its reason).

Exact next steps, in order:
1. Scoring: when DONE exists, `tt-project/harness/bin/fasth3-score-bean up --fresh` must read usable on
   yyz2-c31u02, bean-off gone, parity values in tt-project/state/fasth3-score/bean-parity.yyz2-c31u02.
   FAILED: quote the last 20 lines of parity.yyz2-c31u02.log and chain.log; bean-off is back by the chain.
2. Checks: when stage-checks1551.rc is 0 (STAGE_OK): `tt-project/harness/bin/fasth3-checks-seed-mirror
   yyz2-c31u02` (MIRROR_OK; the mirror is ~/.tt-project/check-mirrors/<key>.git on the box: add its ledger entry
   with the path the tool prints), then `tt-project/harness/bin/fasth3-checks-spill-pre yyz2-c31u02` exit 0,
   then the proof: one checks run that ran on yyz2-c31u02 (`tt-project/harness/bin/fasth3-checks-spill-ran`,
   task 1520's landing checks). Never change delivery.checks_spill_hosts or checks.load_guard.
3. Cores, where task 1536 can see them: scoring takes at most 8 processes x 2 threads at nice 19 on the CPUs
   left after weka (0-3,32-35) and after pinned processes of the account (the render's 16-31, a checks shard's
   4-5,36-41): within 6-15,42-63. Checks: 4-5,36-41.
4. result.json with HOSTS:, SCORING:, CHECKS-OVERFLOW: lines; second host yyz2-d30u08 when Quad's row reads free.
