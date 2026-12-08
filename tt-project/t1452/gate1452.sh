#!/bin/bash
# FastH3 task 1452: read-only gate check for device jobs on yyz2-d35u08. Exit 0 when both owners' files allow a
# FastH3 device job now (Quad's box-status row says yes; tt-buddy's list says device_jobs true), else 1.
exec python3 -I - <<'PY'
import json, sys
ok_q = ok_b = False
try:
    for line in open("/home/smarton/quad/results/yyz2-803/box-status.tsv", errors="replace"):
        f = line.rstrip("\n").split("\t")
        if f and f[0] == "d35u08" and len(f) > 5:
            ok_q = f[5].strip().lower().startswith("yes")
    d = json.load(open("/home/smarton/tt-buddy-work/tt-project/state/free-device-boxes.json"))
    for b in d.get("boxes", []):
        if b.get("box") == "yyz2-d35u08":
            ok_b = bool(b.get("device_jobs")) and b.get("claimed_by") == "FastH3"
except Exception as e:
    print("gate1452: files not readable:", type(e).__name__)
    sys.exit(1)
print("gate1452: yyz2-d35u08 device jobs for FastH3:", "yes" if (ok_q and ok_b) else "not yet (both owners' files must say yes)")
sys.exit(0 if (ok_q and ok_b) else 1)
PY
