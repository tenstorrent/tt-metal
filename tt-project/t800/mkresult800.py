#!/usr/bin/env python3
"""mkresult800.py <result-base.json> <diag240877.txt> <commits>: task #800's final hand-off on stdout.

done when job 240877's log shows exa767.sh's own root-disk refusal ("[t767] / at NN%") and no other FastH3 job
failed on bh-glx-120-a06u08 since the move; needs_review otherwise, with what the log shows instead. Called by
tunnel-back.sh; the diag file is that script's read of exabox.
"""
import json, re, sys

base, diag, commits = sys.argv[1], sys.argv[2], sys.argv[3]
r = json.load(open(base)); d = open(diag, errors="replace").read()
m = re.search(r"\[t767\] / at (\d+)%", d)
first = re.search(r"first error line:\n(.*)", d)
first = first.group(1).strip()[:200] if first and first.group(1).strip() and not first.group(1).startswith("---") else "none found"
sec = d.split("--- our jobs on bh-glx-120-a06u08 since the move:")[-1].split("\n---")[0] if "--- our jobs on bh-glx-120-a06u08 since the move:" in d else ""
# a job that asks for a repeat (exit 75) shows as FAILED 75:0 in sacct: not a failure
others = [l.split()[0] for l in sec.splitlines() if "FAILED" in l and " 75:0 " not in l and not l.split()[0].startswith("240877")]
if m:
    confirm = (f"its log shows `[t767] / at {m.group(1)}%`, the job script's own root-disk check (exa767.sh line 28, limit 88%); tree, run folder, "
               "weights and kernel cache are on /data, the same on every node, so nothing was missing, and task 767 is told.")
    short = f"`[t767] / at {m.group(1)}%`, exa767.sh's own root-disk check (limit 88%)"
else:
    confirm = ("NOT CONFIRMED: from local records I expected exa767.sh's own root-disk check (limit 88%; the node's / was at 91% in pre-check job 240835), "
               f"but the job's log does not show that line; its first error line: {first} (tt-project/t800/diag240877.txt has the last 20 lines).")
    short = f"cause not confirmed by its log (first error line: {first})"
state = "exabox-login did not answer from about 06:00 PST 11-27 (the login node refused new ssh connections, 'Exceeded MaxStartups'; the tunnel was fine: user msg #1120); when FastH3's shared connection came up this hand-off's script read the job log, synced the toolkit, recorded the node's root-disk use and rewrote JOBS.md."
if others:
    state += f" Other FastH3 jobs FAILED on bh-glx-120-a06u08 since the move and need a look: {', '.join(others)}."
r["status"] = "done" if m and not others else "needs_review"
r["summary"] = r["summary"].replace("{CONFIRM}", confirm).replace("{STATE}", state)
for t in r["tried"]:
    t["result"] = t["result"].replace("{CONFIRM_SHORT}", short)
r["artifacts"] = [a.replace("{COMMITS}", commits) for a in r["artifacts"]]
if r["status"] == "needs_review":
    r["question"] = "Judge tt-project/t800/diag240877.txt: job 240877's cause and any other failed FastH3 job on bh-glx-120-a06u08; take the node out with `tt-project/harness/bin/fasth3-exabox-conn ssh rm /data/smarton/fasth3/nodes/bh-glx-120-a06u08.ok` if jobs keep failing there."
print(json.dumps(r, indent=1))
