#!/bin/bash
# t774 submit: its device jobs go last on blx04. Refuses (exit 75, the chain retries) while a t769 chain is live or
# any FastH3 job is running or queued during 90 s of looking; then hands the spec to t769's blx04-submit.sh, which
# holds the box rules (health, occupancy, device-lint, one FastH3 job at a time, the broker lock).
SPEC=${1:?spec}; P=/home/smarton/fasth3/tt-metal/tt-project
for plan in $P/t769/*.plan; do
  [ -e "$plan" ] || continue; n=${plan%.plan}
  [ ! -e $n.done ] || continue
  if [ -n "$(find $n.state $n.log -mmin -20 2>/dev/null | head -1)" ]; then
    echo "blx04: t769 chain $(basename $n) is live: t774 goes after it"; exit 75; fi
done
for i in 1 2 3 4 5 6 7 8 9; do
  if tt-device-mcp status 2>/dev/null | sed -n '/^RUNNING/,/^RECENT/p' | grep -q 'fasth3/'; then
    echo "blx04: a FastH3 job is running or queued: t774 goes after it"; exit 75; fi
  sleep 10
done
exec bash $P/t769/blx04-submit.sh "$SPEC"
