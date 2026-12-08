#!/bin/bash
# FastH3 task 1528: own copy of tt-project/t1467/gate1467.sh at fasth3-opt e586be182c02 for the yyz2-d26u02 picture lane; the rule is unchanged.
# FastH3 task 1467: may a FastH3 device job go to a Beanfield lane box through tt-buddy's broker now?
#   bash tt-project/t1528/gate1528.sh [yyz2-d26u02|yyz2-d35u08]      (default yyz2-d26u02)
# Read only, on blx04, model-free. Both owners' files must say yes:
#   Quad's box-status row of the box: the "others may run device jobs" field starts with yes;
#   tt-buddy's free-box list (written within the last 30 min): reachable, free, no blockers (yyz2-d26u02 is a reserve
#   serving box: a warmed serving worker there reads as not free), device_jobs true, its broker on the box and the
#   route "broker", and no other project's claim.
# Exit 0 yes, 1 not yet or files not readable. Run it before EACH job (start1467.sh and chain1467.sh do; run1467.sh
# reads it while a job runs and asks the job to stop when it says no for a minute).
exec python3 -I - "${1:-yyz2-d26u02}" <<'PY'
import json, os, sys, time
BOX = sys.argv[1]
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
ok_b = (b.get("reachable") is True and b.get("free") is True and not b.get("blockers")
        and bool(b.get("device_jobs")) and b.get("broker") is True and b.get("device_route") == "broker"
        and b.get("claimed_by") in (None, "", "FastH3") and age < 1800)
print("gate1528: %s device jobs for FastH3 through tt-buddy's broker:" % BOX,
      "yes" if (ok_q and ok_b) else "not yet (both owners' files must say yes)")
print("  Quad's row:", "|".join(row[1:7]) if row else "none")
print("  tt-buddy's list (%d s old): reachable %s, free %s, blockers %s, device_jobs %s, broker %s, route %s, claimed_by %s" % (
    age, b.get("reachable"), b.get("free"), b.get("blockers"), b.get("device_jobs"), b.get("broker"),
    b.get("device_route"), b.get("claimed_by")))
sys.exit(0 if (ok_q and ok_b) else 1)
PY
