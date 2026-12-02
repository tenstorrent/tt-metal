#!/bin/bash
# gate1143.sh <name> <label> <plan> [<optional plan>|-] [<max jobs>]
# Starts chain1143.sh with the same arguments once fewer than 3 jobs of task #1143 wait or run on blx04 (the spec's
# limit of 3). One chain passes at a time: the gate is held until that chain's job is with the broker.
# Launch: ttp detach --idle-ok "waits on the blx04 broker" <name> -- bash gate1143.sh <name> <label> <plan> ...
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); N=${1:?name}
exec 9> "$D/.gate.lock"; flock 9
while :; do
  st=$(tt-device-mcp status 2>/dev/null) || st=
  if printf '%s\n' "$st" | grep -q '^RECENT'; then
    n=$(printf '%s\n' "$st" | awk '/^RECENT/ { exit } /t1143\/run1143/ { n++ } END { print n + 0 }')
    [ "$n" -ge 3 ] || break
  fi
  sleep 60
done
echo "gate: $n jobs of task #1143 wait or run on blx04: $N starts $(TZ=America/Los_Angeles date '+%H:%M PST')"
bash "$D/chain1143.sh" "$@" 9>&- &
pid=$!
until grep -qE "^$N\.[0-9]+[[:space:]]job[[:space:]]" "$D/$N.state" 2>/dev/null || ! kill -0 $pid 2>/dev/null; do sleep 10; done
flock -u 9; exec 9>&-
wait $pid
