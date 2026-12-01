#!/bin/bash
# t1066: once the scoring pass (after1066) has ended, make the per-arm montages for the look (score1066.py looks).
# Run detached: ttp detach looks1066 --idle-ok "waits on the scoring pass" -- bash tt-project/t1066/looks1066.sh
RC=${1:-/home/smarton/fasth3/tt-metal/tt-project/state/runs/3876/after1066.rc}
cd /home/smarton/fasth3/tt-metal || exit 2
until [ -e "$RC" ]; do sleep 30; done
echo "after1066 rc=$(cat "$RC") $(TZ=America/Los_Angeles date +%H:%M) PST"
tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1066/score1066.py looks
rc=$?
echo "looks rc=$rc $(TZ=America/Los_Angeles date +%H:%M) PST"
exit $rc
