#!/bin/bash
# FastH3 task 1528: own copy of tt-project/t1467/gate1467.sh at fasth3-opt e586be182c02 for the yyz2-d26u02 picture lane; the rule is unchanged.
# FastH3 task 1467: may a FastH3 device job go to a Beanfield lane box through tt-buddy's broker now?
#   bash tt-project/t1528/gate1528.sh [yyz2-d26u02|yyz2-d35u08] [OWN_JOB_ID ...]     (default yyz2-d26u02)
# Read only, on blx04, model-free. Both owners' files must say yes:
#   Quad's box-status row of the box: the "others may run device jobs" field starts with yes;
#   tt-buddy's free-box list (written within the last 30 min): reachable, free, no blockers (yyz2-d26u02 is a reserve
#   serving box: a warmed serving worker there reads as not free), device_jobs true, its broker on the box and the
#   route "broker", and no other project's claim.
# OWN_JOB_ID (task 1528, job 019 of 12-08): tt-buddy's list reads the python of a broker job as 'a process outside
# the broker holds the device' (blocker 'holder', free False) until its next 10-minute read. With the broker ids of
# our own jobs given (the running one, or the one that just ended), a list whose only blocker is 'holder' and whose
# broker RUNNING block names one of those ids counts as yes: the holder it read was our own job. Before a new job
# the live holders read on the box (job1528.sh holders) still has to print 'holders: none'.
# Exit 0 yes, 1 not yet or files not readable. Run it before EACH job (start1467.sh and chain1467.sh do; run1467.sh
# reads it while a job runs and asks the job to stop when it says no for a minute).
exec python3 -I - "${1:-yyz2-d26u02}" "${@:2}" <<'PY'
import json, os, sys, time
BOX = sys.argv[1]
OWN = set(a.lstrip("0") for a in sys.argv[2:] if a.isdigit())
if BOX not in ("yyz2-d26u02", "yyz2-d35u08"):
    print("gate1528: yyz2-d26u02 or yyz2-d35u08")
    sys.exit(1)
Q = "/home/smarton/quad/results/yyz2-803/box-status.tsv"
L = "/home/smarton/tt-buddy-work/tt-project/state/free-device-boxes.json"
try:
    row = None
    for line in open(Q):
        f = line.rstrip("\n").split("\t")
        if f and f[0] == BOX[5:]:
            row = f
    b = next(x for x in json.load(open(L))["boxes"] if x.get("box") == BOX)
    age = time.time() - os.path.getmtime(L)
except Exception as e:
    print("gate1528: files not readable:", type(e).__name__)
    sys.exit(1)
ok_q = row is not None and len(row) > 5 and row[5].strip().lower().startswith("yes")
running = set()
for line in (b.get("broker_status") or "").split("QUEUED")[0].splitlines()[1:]:
    w = line.split()
    if w and w[0].isdigit():
        running.add(w[0].lstrip("0"))
ours = b.get("blockers") == ["holder"] and bool(OWN & running)
idle = b.get("free") is True and not b.get("blockers") and bool(b.get("device_jobs"))
ok_b = (b.get("reachable") is True and (idle or ours) and b.get("broker") is True
        and b.get("device_route") == "broker" and b.get("claimed_by") in (None, "", "FastH3") and age < 1800)
print("gate1528: %s device jobs for FastH3 through tt-buddy's broker:" % BOX,
      "yes" if (ok_q and ok_b) else "not yet (both owners' files must say yes)")
print("  Quad's row:", "|".join(row[1:7]) if row else "none")
print("  tt-buddy's list (%d s old): reachable %s, free %s, blockers %s, device_jobs %s, broker %s, route %s, claimed_by %s" % (
    age, b.get("reachable"), b.get("free"), b.get("blockers"), b.get("device_jobs"), b.get("broker"),
    b.get("device_route"), b.get("claimed_by")))
if ours:
    print("  the holder it read is our own broker job %s (its RUNNING block): counted as yes" % sorted(OWN & running))
sys.exit(0 if (ok_q and ok_b) else 1)
PY
