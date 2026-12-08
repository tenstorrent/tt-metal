#!/bin/bash
# gate1517.sh <name> <label> <plan> [max jobs]: waits until blx04 is no longer held for its users
# (harness/bin/fasth3-blx04-users-first exits 0), then runs chain1517.sh with the same arguments. Nothing is submitted
# while the hold lasts. Gives up with exit 75 after T1517_GATE_WAIT seconds (default 5400).
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1517; N=${1:?name}
now() { TZ=America/Toronto date '+%H:%M %Z'; }
end=$(( $(date +%s) + ${T1517_GATE_WAIT:-5400} ))
until "$P/harness/bin/fasth3-blx04-users-first" > /dev/null 2>&1; do
  [ "$(date +%s)" -lt "$end" ] || { echo "$(now) $N: blx04 is still held for its users: nothing submitted" | tee -a "$D/$N.log"; exit 75; }
  sleep 60
done
echo "$(now) $N: blx04 is not held for users: the chain starts" | tee -a "$D/$N.log"
exec bash "$D/chain1517.sh" "$@"
