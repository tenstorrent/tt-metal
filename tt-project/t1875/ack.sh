#!/bin/bash
# chore 1: confirm FastH3/ stayed gone after a lock probe, then ack; writes the final hand-off to $TTP_RESULT
cd /home/smarton/fasth3/tt-metal || exit 1
ttp lock --probe blx04 >/dev/null 2>&1
sleep 5
t=$(TZ=America/Los_Angeles date +%H:%M)
S2="Steps 2-4 done earlier: detach --step none test rc 0 and upstream 19581b82483448ad acked; five blocker lines closed; follow-up 21298 dropped."
if [ -e FastH3 ]; then
  python3 -I - "$t" "$S2" <<'PY' > "$TTP_RESULT"
import json,sys
print(json.dumps({"status":"needs_review","summary":"FastH3/ came back at %s PST after ttp lock --probe blx04, so upstream note e3543a6107cb6056 was NOT acked; look at what made it. %s"%(sys.argv[1],sys.argv[2]),"no_push":"chores and records only"}))
PY
  exit 0
fi
out=$(ttp upstream --ack e3543a6107cb6056 "removed FastH3/ at 02:17 PST 12-14 (one file, no symlink, not open); absent at $t PST after 'ttp lock --probe blx04' run from the repo root (ttp 0.2.2294)" 2>&1 | head -2)
python3 -I - "$t" "$S2" "$out" <<'PY' > "$TTP_RESULT"
import json,sys
print(json.dumps({"status":"done","summary":"Step 1 done: FastH3/ removed 02:17 PST 12-14, absent at %s PST after ttp lock --probe blx04; upstream e3543a6107cb6056 acked (%s). %s"%(sys.argv[1],sys.argv[3],sys.argv[2]),"no_push":"chores and records only"}))
PY
exit 0
