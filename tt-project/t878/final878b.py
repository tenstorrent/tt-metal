#!/usr/bin/env python3
"""Task 878: print the final hand-off (JSON) after the second pre-check round. Run by finish2.sh.

usage: final878b.py <committed|uncommitted> <node>...
It takes final878.py's hand-off (first round, run folders, trees) and adds the second round's verdict files.
"""
import json
import re
import subprocess
import sys

T = "tt-project/t878"
base = json.loads(subprocess.check_output([sys.executable, f"{T}/final878.py", f"{T}/trees-removed.txt", sys.argv[1]]))
rows, with_job, not_idle, passed = [], 0, 0, 0
for node in sys.argv[2:]:
    v = open(f"{T}/stage-{node}.verdict").read().strip()
    job = re.search(r"job (\d+)", v)
    huge = re.search(r"HugePages_Total: (\d+) HugePages_Free: (\d+)", v)
    mem = re.search(r"only \d+ G of host memory available \(need \d+ G\)", v)
    state = re.search(r"Slurm shows it \[(\w+)\]", v)
    if v.startswith("PASS"):
        res, passed = "passed", passed + 1
    elif huge:
        res = f"{huge.group(2)} of {huge.group(1)} hugepages free"
    elif mem:
        res = mem.group(0)
    elif state:
        res, not_idle = f"{state.group(1)} at its turn, no job submitted", not_idle + 1
    else:
        res = v[:160]
    with_job += bool(job)
    rows.append(f"{node} ({'job ' + job.group(1) if job else 'no job'}): {res}")
ids = re.findall(r"recorded #(\d+)", open(f"{T}/ledger.log").read())
changes = ", ".join(dict.fromkeys(["6459", "6468", "6474"] + ids))
base["summary"] = base["summary"].split("Machine changes:")[0].rstrip() + (
    f" Second round after 18:25 PST 11-27 on {len(rows)} nodes idle then (5 not tested before, bh-glx-120-a09u08 and "
    f"bh-glx-120-b09u08 retried): {'; '.join(rows)}. {passed} passed, so no node was added and no job was moved. "
    "At 18:21 PST /data had 505,271 inodes free. Also at 18:21 PST: bh-glx-120-a07u02, our last device node in "
    "FH_NODES, has a .bad file since 17:57 PST (jobs 242319 and 242056: 8 of 33 chips read 0xffffffff, 'the board "
    "needs a reset by the cluster's admins'), so with bh-glx-120-a07u08 kept off for the same fault our device jobs "
    "can run only on bh-glx-120-a06u08, which another tenant holds (job 242341 pending on it, 242320 pending on "
    "Resources). The 17:25 PST update is settled: fh-lib.sh was committed by 7d04728d6d1 and e1f5c26503f (mine), "
    "test_allones.sh by task #847's 7d2792570eb; tp-commit --check lists none of mine. "
    f"Machine changes: {changes}."
)
m = base["metrics"]
m["nodes_prechecked"] += with_job
m["nodes_skipped_allocated"] += not_idle
m["nodes_passed"] += passed
m["round2_nodes"] = len(rows)
m["free_inodes_1821pst"] = 505271
m["machine_changes"] = changes
base["tried"].append(
    {
        "title": "second pre-check round on 7 nodes idle at 18:21 PST",
        "outcome": "rejected",
        "result": f"{passed} of {len(rows)} passed: " + "; ".join(rows),
    }
)
base["artifacts"] += [f"{T}/final878b.py", f"{T}/finish2.sh"]
base["followups"].append(
    {
        "title": "Exabox: both FH_NODES device nodes read all ones on 8 chips; they need a reset by the cluster's admins",
        "spec": (
            "Goal: get FastH3 a working exabox device node again. Evidence: /data/smarton/fasth3/nodes/"
            "bh-glx-120-a07u02.bad, written 17:57 PST 11-27 by jobs 242319 and 242056 ('8 of 33 chips read 0xffffffff "
            "(clock, id or firmware; clocks as found: 24x1350 8x4294967295): the board needs a reset by the cluster's "
            "admins'); bh-glx-120-a07u08 has had the same fault since before task #878 (FH_KEEP_OFF, no ticket). Task "
            "#878 pre-checked 24 other idle nodes: none has free hugepages (cluster default 1412 with 0 free; only "
            "root changes it), so no other node can take device jobs. Left: bh-glx-120-a06u08 (4236 hugepages, 2824 "
            "free), shared with other tenants. Steps: check whether a task already reported the a07u02 fault; if not, "
            "decide who asks the cluster's admins for the reset of both boards (a ticket like DIIM-909 for the other "
            "kept-off nodes) and for hugepages on one more bh_wan_machines node; no reset from our side."
        ),
    }
)
print(json.dumps(base, indent=1))
