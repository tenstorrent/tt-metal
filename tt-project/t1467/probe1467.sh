#!/bin/bash
# FastH3 task 1467: model-free wait probe. Read-only: it reads tt-buddy's free-box list and the clock, nothing else,
# and touches no box. Exit 0 once the list says tt-buddy's broker is on yyz2-d35u08 (the entry's "broker" is true or
# its "device_route" is "broker"), or once the cap has passed (21:00 PST 2026-12-07); every other result (list not
# readable, no entry, no broker yet) is exit 1 with the same line.
#   bash tt-project/t1467/probe1467.sh      (run in the project root)
exec python3 -I - <<'PY'
import json, sys, time
CAP = 1796706000  # 2026-12-07 21:00:00 PST
on = False
try:
    d = json.load(open("/home/smarton/tt-buddy-work/tt-project/state/free-device-boxes.json"))
    for b in d.get("boxes", []):
        if b.get("box") == "yyz2-d35u08":
            on = b.get("broker") is True or b.get("device_route") == "broker"
except Exception:
    on = False
if on:
    print("probe1467: tt-buddy's list says its broker is on yyz2-d35u08")
    sys.exit(0)
if time.time() >= CAP:
    print("probe1467: cap 21:00 PST 12-07 passed with no broker on yyz2-d35u08 in tt-buddy's list")
    sys.exit(0)
print("probe1467: waiting for tt-buddy's broker on yyz2-d35u08 (its list has none yet; cap 21:00 PST 12-07)")
sys.exit(1)
PY
