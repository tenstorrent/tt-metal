# Task 1492 notes (Sol-Attn on Flash for text requests: seeds 45, 46, 47 of the moving-camera scene)

## Done
- Rule addendum written before any clip: /home/smarton/fasth3/private/flash/RULE-add-1492.txt
  (2026-12-08 00:37 PST, sha256 3d829ecb...9a572). Verdict follows it exactly. Six-seed mean of ratio_own
  at most 1.100: the three new ratios must sum to at most 3.283 (1474's are 1.146, 1.011, 1.160).
- Scripts here are name-changed copies of task 1474's (run/chain/seq/post/qual, blx04-submit.sh from the
  harness template). One real change: drive_flash1492.py takes seeds 42-47 in a plan token.
- Data folder /home/smarton/fasth3/data/t1492: tree-5335e68f5e7e (reflink copy of 1474's tree), cases.json,
  tmp, out. Tree sha 5335e68f5e7e52bb6e56464bd7038272416e010c, build of t1442, dit_cache of t1444 (read-only).

## Arms and plan
- P = label flashp1 (H3_SOL_ATTN=1, forwards 1-2 dense), D = label flashd1 (dense).
- Plan per arm (one 600 s job each): wcams-n243-f6-t-s45,cams-n243-f6-t-s45,cams-n243-f6-t-s46,cams-n243-f6-t-s47

## State 2026-12-08 00:50 PST (run 5528)
- jit copied (data/t1492/jit, reflink of data/t1474/jit). rows1492.py tested on synthetic frames.
- CPU proof: run1492.sh check ok for flashp1 and flashd1; collect of flashp1 shows test_t1205[NOTSET-4x8] (p45.collect.log).
- Gates at 00:47 PST: fasth3-box-health "broker up, device not held"; occupancy: no live stream; broker line had
  job 014 (t1491) running and 015 (t1482) queued, both ours.
- Lane launched 00:48 PST: ttp detach lane1492 (run 5528; log state/runs/5528/lane1492.log, pid in lane1492.pid).
  It runs seq1492.sh lanea (chain p45 = arm P, then chain d45 = arm D), then qual1492.sh, rows1492.py, post1492.py.
  P job = broker job 016 (submitted 00:48 PST). D job id: d45.state once P has ended.
- Scoring route at 00:48 PST: both Beanfield hosts do not answer (fasth3-score-bean up: usable false). VBench not run
  unless fasth3-score finds a route at the reading wake.
- Wait probe: bash tt-project/t1492/wait1492.sh (lane pid gone and no job of p45/d45 live at the broker).

## Next step (the wake after the lane ended)
1. Read state/runs/5528/lane1492.log (one line a step), lanea.seq, p45.done, d45.done. A chain that did not end 0:
   quote the job log's last 20 lines and first error line (data/t1492/out/<label>/run.log), then decide by the addendum
   (a clip is rendered again only when its job failed or was preempted before the clip was written).
2. Stop condition first (addendum). Then LOOK before numbers: data/t1492/post/flashp1-vs-flashd1/look/
   (<k>-page.mp4, <k>-dense-sparse.mp4, <label>-<k>-diff.mp4, crops <k>-{centre,left,right,ground}.png, k = cams-n243-f6-t-s45..47),
   through a viewer subagent that has not seen the numbers.
3. Numbers: /home/smarton/fasth3/private/flash/timings/ROWS-flash-sol-text-1492.txt (six-seed line, detail),
   QUAL-flashp1-vs-flashd1-cams-s45-47.txt (first pass, pulse), ROWS-port-1492.txt (seconds, stage split).
4. VBench only through fasth3-score if a host answers. Note "ROWS flash sol text" (3 parts at most), ttp obligation
   receipt o569, result.json with message, cells, no_push, gap and reconcile lines; on a pass a landing follow-up.
