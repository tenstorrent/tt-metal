#!/bin/bash
# t1048: measure the QKV confirm clips while the chain's later jobs run, so the scoring after the last job has little
# left to do (confirm1048.py measure: the shimmer rows and first passes of the clips on disk; chain1048q.sh's score
# reads them). One fasth3-cpu call at a time: the chain's own score waits its turn on the same lock. Ends once the
# chain has scored or ended, or after 4 h.
#   ttp detach pre1048q --idle-ok "waits on the blx04 broker" -- bash premeasure1048q.sh
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
end=$(( $(date +%s) + 14400 ))
while [ ! -e $D/chain1048q.scored ] && [ ! -e $D/chain1048q.done ] && [ "$(date +%s)" -lt $end ]; do
  $P/harness/bin/fasth3-cpu $PY -I $D/confirm1048.py measure 2>&1 | grep -vE 'RuntimeWarning|np\.where' || true
  sleep 60
done
echo "premeasure ends $(TZ=America/Los_Angeles date '+%H:%M PST')"
