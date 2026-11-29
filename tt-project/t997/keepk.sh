#!/bin/bash
# keepk.sh: keeps the t2va keyframe chain (chain997k: labels k10, k6) queued while sulphur holds blx04 for its own
# tests. chain997.sh gives up after 160 refused submits (2 h); sulphur's test hold of 19:38 PST 11-28 can stand until
# 01:38 PST 11-29. This waits for the chain that runs (or ran) to end, and starts it again while it ended with no job
# submitted, at most 4 times. It adds no device job: a chain that submitted one is never started again here.
# End marker: chain997k.end (the last chain997k.done; 0 = both labels ended 0), which postk.sh waits for.
# Launch: ttp detach keepk --idle-ok "waits on the blx04 broker" -- bash tt-project/t997/keepk.sh
set -uo pipefail
T=/home/smarton/fasth3/tt-metal/tt-project/t997; SHA=2a13c065d65121e1f110bc8aba01e83993566208
say() { echo "[keepk] $(TZ=America/Los_Angeles date '+%F %T %Z') $*"; }
submitted() { grep -qE 'job=[0-9]' $T/chain997k.results 2> /dev/null || grep -qP '\tjob\t[0-9]' $T/chain997k.state 2> /dev/null; }
rm -f $T/chain997k.end
END=$(($(date +%s) + 10 * 3600))
until [ -s $T/chain997k.done ]; do
  [ "$(date +%s)" -lt $END ] || { say "chain997k not done after 10 h"; echo 3 > $T/chain997k.end; exit 3; }
  sleep 30
done
n=0
until submitted || [ -e $T/chain997k.safety_stop ] || [ $n -ge 4 ]; do
  n=$((n + 1)); say "chain997k ended $(cat $T/chain997k.done) with no job submitted: start $n of 4"
  bash $T/chain997.sh k $SHA k10 k6 < /dev/null || true
done
cp $T/chain997k.done $T/chain997k.end.tmp && mv $T/chain997k.end.tmp $T/chain997k.end
say "chain997k ended $(cat $T/chain997k.end) after $n more start(s): $(tr '\n' ';' < $T/chain997k.results)"
[ "$(cat $T/chain997k.end)" = 0 ]
