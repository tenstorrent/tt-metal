#!/bin/bash
# Task 1538: after the chain's done file appears, run after-chain.sh (rows and pictures, CPU only, through fasth3-cpu).
# Usage: post1538.sh [LABEL]   Launched detached beside the chain; ends 0 when after-chain.sh ran clean, 4 when the
# chain's done file did not appear within 100 minutes, else after-chain.sh's exit code.
D=$(cd "$(dirname "$0")" && pwd); LABEL=${1:-v1tl}
end=$(($(date +%s) + 6000))
while [ ! -e $D/chain1538.done ]; do
  [ "$(date +%s)" -lt $end ] || { echo "post1538: no chain1538.done after 100 minutes"; exit 4; }
  sleep 20
done
echo "post1538: chain done file reads '$(cat $D/chain1538.done)' at $(TZ=America/Toronto date '+%H:%M %Z')"
bash $D/after-chain.sh "$LABEL"; rc=$?
echo "post1538: after-chain.sh rc=$rc at $(TZ=America/Toronto date '+%H:%M %Z')"
exit $rc
