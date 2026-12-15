#!/bin/bash
# FastH3 lane on om-f3-gbh02: the hold check that ROUTE's hold= line names (task 1936, 2026-12-15).
# The serving project's word (its note d47fb0cb72c3a90d): the box's broker runs their idle check itself at
# admission, so a lane job does not ask it. A job that polls reads the keyless /health on the box host and gives
# way only when jobs_running > 0 or queue_depth > 0: those are user jobs. preparing is not a user.
# exit 0: no user job (or /health unread: the broker's stop signal decides); exit 1: a user job runs or waits.
U=${1:-http://127.0.0.1:19090/health}
J=$(curl -fsS -m 8 "$U" 2> /dev/null) || { echo "hold-health: /health unread, not counted as a user job"; exit 0; }
python3 -I -c '
import json, sys
try:
    h = json.loads(sys.argv[1])
    if not isinstance(h, dict):
        raise ValueError
except ValueError:
    print("hold-health: /health is no JSON object, not counted as a user job")
    sys.exit(0)
def n(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return v
    if isinstance(v, (list, dict, str)):
        return len(v)
    return 0
jr, qd = n(h.get("jobs_running")), n(h.get("queue_depth"))
busy = jr > 0 or qd > 0
print("hold-health: jobs_running=%s queue_depth=%s preparing=%s: %s"
      % (jr, qd, h.get("preparing"), "busy, a user job runs or waits" if busy else "no user job"))
sys.exit(1 if busy else 0)
' "$J"
