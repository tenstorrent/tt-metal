# task #1106 notes (worker, written 13:06 PST 2026-12-01)

Head: 1e65a37d3ef8 = ltx-rt's tip 131ab76fe28e + my two code commits (91 added lines):
- 069ae7806ea3 the learned latent upscaler takes a first-pass height that does not split over the mesh rows
- 1e65a37d3ef8 the early refusal (task #1104's unlanded 3158c263a249, written my way, per the 12:51 PST update)

Done: premise, design, host tests (80 passed, runs/4020/host-tests-2.log), ponytail review pass
(runs/4020/ponytail.json), `ttp checks --target origin/ltx-rt` 4 checks passed on 1e65a37d3ef8 (runs/4020/checks.out),
RULE.txt written 12:37 PST in /home/smarton/fasth3/private/fine-noise/two-pass-upscaler-rows/.

Running detached (started 13:01 PST from run 4020):
- chain1106-rows: `tt-project/t1106/chain1106.sh <head> rows` -> blx04 job 990 (queued 12:59:52 PST behind job 989,
  another project's 25 min job). Log tt-project/t1106/chain1106-rows.log; ends with chain1106-rows.done / .results.
  Job output: /home/smarton/fasth3/data/t1106/rows/ (results.jsonl, renders.jsonl, run.log).
- after1106: `tt-project/t1106/after1106.sh <head>` waits for chain1106-rows.done, runs gate1106.py
  (-> tt-project/t1106/after1106.gate), sends the `rows-parity:` note and notify once (guard after1106.noted), then
  the export and measures through fasth3-cpu (cpu1106.sh -> m1106.py). rc file: runs/4020/after1106.rc
  (31 no results, 32 gate failed, 33 a 1024x768 clip missing).

Next wake (reads and judges):
1. tt-project/t1106/after1106.gate and after1106.log; confirm the note went (after1106.noted). Job failed: quote the
   last 20 lines of /home/smarton/fasth3/data/t1106/rows/run.last.log and its first error line; one retry allowed
   (a job cut by a reboot or expired in the queue does not count).
2. /home/smarton/fasth3/data/t1106/measures/shimmer-table.txt (rule: device / host <= 1.10x), measures/bg/*.jsonl
   (bgstab against the dense anchor; a clip that swims does not land), stills ghost-ca-s6.f{120..200}.jpg in the
   output folder (look, say it was by AI on stills). Write TABLE.txt there: export line, attention mode dense on every
   row, reconcile split of the 1024x768 request from rows/renders.jsonl, time against 7.0 s, gap to 3.7 s.
3. Landing, each size on its own check: `git ls-remote https://github.com/tenstorrent/tt-metal.git refs/heads/ltx-rt`
   (ssh fetch has no agent since the reboot). Tip still 131ab76fe28e and head unchanged: the rows job is the
   landing-head job (say so); else `chain1106.sh <new head> land` within the job limit (2 jobs + one retry, never over
   600 s). Land branch from 1e65a37d3ef8 (code commits only, no notes), `ttp push --detach`, then
   `ttp note "landed: <sha> ..."` (3158c263a249 carried as 1e65a37d3ef8) and ONE `ttp note --to sulphur` ending
   `[Authored by AI]`.
4. Hand-off: step 10 (the 736x416 route), `ttp obligation receipt o379`, `tp-commit --check`, scratch removed.
