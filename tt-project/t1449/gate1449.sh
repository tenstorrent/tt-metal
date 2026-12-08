#!/bin/bash
# gate1449.sh <name> <label> <plan> [<optional plan>|-] [<max jobs>]
# Holds chain1449.sh back while a HyperFlow Flash job (task #1474's chains, or any FastH3 job whose command names
# flash) runs or waits on blx04: flash jobs go first among FastH3's (message id 3774), and fasth3-blx04-locked-run
# ranks no task above another by that label. Two reads 45 s apart with none, then the chain starts with the same
# arguments. After T1449_GATE_MAX seconds (default 4 h) it gives up with exit 75 and submits nothing.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); N=${1:?name}
MAX=${T1449_GATE_MAX:-14400}; t0=$(date +%s); clean=0; said=
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
flash() {  # ids of flash jobs running or waiting; "unread" when the broker gives no answer
  local st id
  st=$(timeout 30 tt-device-mcp status 2>/dev/null) || { echo unread; return; }
  for id in $(printf '%s\n' "$st" | awk '/^RECENT/ { exit } /^QUEUED/ { q = 1 } /fasth3\// { id = q ? $2 : $1; if (id ~ /^[0-9]+$/) print id }'); do
    timeout 30 tt-device-mcp status -j "$id" 2>/dev/null | grep -aiqE 'tt-project/t1474/|flash' && echo "$id"
  done
  return 0
}
while :; do
  f=$(flash | tr '\n' ' ')
  if [ -z "$f" ]; then
    clean=$((clean + 1))
    [ $clean -lt 2 ] || break
    sleep 45; continue
  fi
  clean=0
  [ "$f" = "$said" ] || { echo "$N: held $(now): flash jobs on blx04: $f" >> $D/$N.log; said=$f; }
  [ $(( $(date +%s) - t0 )) -lt "$MAX" ] || { echo "$N: gate gave up $(now) after $MAX s: flash jobs still on blx04 ($f); nothing submitted" | tee -a $D/$N.log; exit 75; }
  sleep 60
done
echo "$N: no flash job on blx04 $(now): the chain starts" >> $D/$N.log
exec bash $D/chain1449.sh "$@"
