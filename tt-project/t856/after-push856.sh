#!/bin/bash
# t856: after the push, as the on_pass_cmd once pushed856.sh passes. Checks with git ls-remote that ltx-rt holds the
# reviewed head, records it as the commit that supersedes #835 (once), and writes the final hand-off (review.json's
# text plus the e2e job and the tip) to $TTP_RESULT.
# Safe to run twice. Exit 1: not landed as reviewed. 75: GitHub ssh fails. 7: landed, but the supersede record
# failed: no hand-off is written, so the task wakes to finish it.
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t856; WT=$P/tt-project/worktrees/t848
TTP=$P/tt-project/harness/bin/ttp; HEAD_SHA=3f6678aa7edfa52e92c6cf85cb1bfc0150b96b29
cd $WT || exit 2
tip=$(timeout 120 git ls-remote origin refs/heads/ltx-rt | cut -f1)
[ -n "$tip" ] || { echo "git ls-remote failed: GitHub ssh"; exit 75; }
timeout 120 git fetch origin ltx-rt 2>&1 | tail -2 || { echo "fetch failed: GitHub ssh"; exit 75; }
git merge-base --is-ancestor $HEAD_SHA $tip || {
  echo "not landed as reviewed: ltx-rt is $tip and does not contain $HEAD_SHA (a rebased push? compare: git range-diff)"; exit 1; }
echo "landed: ltx-rt $tip contains $HEAD_SHA"
[ -e $D/superseded.done ] || { $TTP task FastH3 superseded 835 $HEAD_SHA && date > $D/superseded.done; } || {
  echo "landed, but 'ttp task FastH3 superseded 835 $HEAD_SHA' failed"; exit 7; }
[ -n "$TTP_RESULT" ] || { echo "no \$TTP_RESULT: not an on_pass_cmd run, no hand-off written"; exit 0; }
TIP=$tip HEAD_SHA=$HEAD_SHA D=$D python3 - <<'PY'
import json, os
from pathlib import Path
e, D = os.environ, Path(os.environ["D"])
rev = json.loads((D / "review.json").read_text())
verdict = (D / "e2e.verdict").read_text().strip().splitlines()[0]
job = verdict.split(" job ")[1].split()[0] if " job " in verdict else "?"
res = dict(rev, status="done", outcome="landed")
res["summary"] = rev["summary"].replace("@JOB@", job).replace("@TIP@", e["TIP"])
res["metrics"] = dict(rev["metrics"], e2e_job_blx04=job, ltx_rt_tip=e["TIP"], pushed_commit=e["HEAD_SHA"])
Path(e["TTP_RESULT"]).write_text(json.dumps(res, indent=1))
print("hand-off written:", res["summary"][:300])
PY
