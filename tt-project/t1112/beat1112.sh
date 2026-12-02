#!/bin/bash
# beat1112.sh: a progress note every 100 minutes while chain1112.sh waits on the blx04 broker (the task's 2-hour
# rule), with no model run. Reads only the chain's own files and the broker's status; ends with the chain.
# Launch: ttp detach beat1112 --step none --idle-ok "a progress note every 100 minutes while the chain waits" -- bash beat1112.sh
D=$(cd "$(dirname "$0")" && pwd); M=$D/chain1112.done
while [ ! -e $M ]; do
  n=0; while [ $n -lt 100 ] && [ ! -e $M ]; do sleep 60; n=$((n + 1)); done
  [ ! -e $M ] || break
  last=$(tail -1 $D/chain1112.results 2>/dev/null); [ -n "$last" ] || last="no job of ours submitted yet"
  q=$(timeout 40 tt-device-mcp status 2>/dev/null | awk '/^QUEUED/ { q = 1; next } /^RECENT/ { q = 0 } q && $2 ~ /^[0-9]+$/ { n++ } END { print n + 0 }')
  hold=$(timeout 40 tt-device-mcp status 2>/dev/null | grep -c 'device HELD' || true)
  t="task #1112 layer-kind pick: the chain still waits on the blx04 broker at $(TZ=America/Los_Angeles date '+%H:%M PST %m-%d') ($q jobs in its queue$([ "$hold" = 0 ] || echo ', the broker holds the device')); jobs of ours so far: $(sort -u $D/chain1112.ran 2>/dev/null | tr '\n' ' '); last event: $last"
  ttp note "$t" > /dev/null 2>&1 || true
  ttp obligation progress o379 "$t" > /dev/null 2>&1 || true
done
