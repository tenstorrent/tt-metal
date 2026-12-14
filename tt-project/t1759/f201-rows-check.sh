#!/bin/bash
# Task 1759, probe for its follow-up: exit 0 once the serving project's f201 voice-row driver (vr3 of its task
# 10744, run 33644; legs through f201's serving worker on ltx-rt b81e9c0ca24f, the tree with the cuts) has voice
# rows to read or has ended; 1 while not. Read only, model-free. Passes on: the driver's end (vr3.rc), 3 ok voice
# rows, 1 ok voice row and no write for 10 minutes, its task ending or moving to another run folder, or END.
RUN=33644
R=/home/smarton/sulphur/ltx-server/tt-project/state/runs/$RUN
END=1797246600   # 03:10 PST 12-14 (vr3 starts no leg after 03:00 PST 12-14)
for f in "$R/vr3.rc" "$R/vr/vr3.rc"; do
    if [ -e "$f" ]; then echo "the serving project's f201 voice-row driver ended: read $R/vr/rows.jsonl"; exit 0; fi
done
hit=$(python3 -I - "$R/vr/rows.jsonl" <<'PY'
import json, os, sys, time
p = sys.argv[1]
try:
    lines = open(p).read().splitlines()
    stale = time.time() - os.path.getmtime(p) > 600
except OSError:
    raise SystemExit(0)
voice = set()
for line in lines:
    try:
        r = json.loads(line)
    except ValueError:
        continue
    name = str(r.get("name", ""))
    if "model" in r and r.get("ok") and name.split("-s")[0] in ("lx-male-new", "lx-male-rep", "lx-female-new", "lx-warm-voice"):
        voice.add(name)
if len(voice) >= 3 or (voice and stale):
    print("f201 has ok voice rows on the tree with the cuts: read %s" % p)
PY
)
if [ -n "$hit" ]; then echo "$hit"; exit 0; fi
show=$(timeout 30 ttp task sulphur show 10744 2>/dev/null)
st=$(echo "$show" | sed -n 2p | sed -n 's/.*status: \([a-z_]*\).*/\1/p')
case "$st" in done|failed|needs_review)
    echo "the serving project's task 10744 ended ($st): read its hand-off for the f201 voice rows"; exit 0 ;;
esac
if { [ "$st" = waiting ] || [ "$st" = queued ]; } && ! echo "$show" | grep -q "runs/$RUN/"; then
    echo "the serving project's task 10744 no longer waits on run $RUN: find its new driver and rows"; exit 0
fi
if [ "$(date +%s)" -ge "$END" ]; then
    echo "past 03:10 PST 12-14: the f201 driver is past its last start (run $RUN); read its end state"; exit 0
fi
echo "no voice rows from f201 yet (the serving project's task 10744, driver vr3 of run $RUN)"
exit 1
