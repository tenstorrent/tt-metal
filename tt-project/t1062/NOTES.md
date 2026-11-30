# t1062 notes (10Eros-Max recipe audit)

State at 15:47 PST 2026-11-30:
- Steps 1 and 2 (CPU audits) are done and sent as `result:` notes (15:20, 15:36, 15:46 PST). The table is
  `RECIPE-table.txt` (copied into the deliverable's RECIPE.txt at the end).
- Device: one blx04 broker job, 743 (submitted 15:42 PST, 600 s, preemptable), log
  `/var/log/tt-device-broker/2026-11-30_234244_743.log`. Driver `drive_t1062.py` through `run1062.sh ... turbo-ra`:
  arms ropefile, ctl, hfsig x hedgehog seeds 42 and 43, 10Eros-Max Turbo 8 forwards all dense exact, one model load.
  Output: `/home/smarton/fasth3/data/t1062/out/044720054576-turbo-ra/` (results.jsonl, frames/, noise/, clips).
- Chain `chain1062.sh 044720054576` (detached as chain1062 from run 3857): waits on the job, reruns after exit 7 or a
  preempt (at most 3 jobs), then `score1062.py` export, measure, note; sends `result: ropefile ...`, then
  `result: hfsig ...`, an obligation o278 progress line, sheets and the page. `chain1062.results` has one line per
  step; `chain1062.done` holds the exit code when it ends.
- Scoring: lossless export (x264 qp 0) under `/home/smarton/fasth3/data/t1062/exports/`; measures in
  `/home/smarton/fasth3/private/fine-noise/recipe-audit/measures.jsonl`; rule `RULE.txt` (never rewritten).

Next step when the chain has ended (`test -e tt-project/t1062/chain1062.done`):
1. Read `chain1062.results`; if a note line says `none`, run the scorer step by hand
   (`harness/bin/fasth3-score --py t1062/score1062.py measure <arm>`, `harness/bin/fasth3-cpu $PY -I t1062/score1062.py note <arm>`).
2. Look at `sheets/fur-s42.png` and `fur-s43.png` (a look by AI on stills), run `t990/bgstab.py` on ctl against each arm.
3. Write RECIPE.txt (answer first, TABLE.txt, RECIPE-table.txt), copy RULE.txt, check index.html.
4. `ttp obligation receipt o278`, delete scratch (`data/t1062/tmp`, `comfy-tree.*`), `tp-commit --check`, result.json
   (`no_push`: findings only).
Not run, with reason: LCM arm (covered by the chat message 1953 row); HyperFlow under 10Eros-Max's list (needs a second
model load, a job of its own: only if the first job leaves room in the 3-job, 30-box-minute limit).
