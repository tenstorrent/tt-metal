#!/bin/bash
# t748: CPU-only reduction of one arm's device profiler CSV on blx06, where the raw CSV stays (reduce748.py).
# No device is opened and nothing of tt-metal is imported.
J=${1:?arm}
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t748; R=/home/smarton/fasth3/data/t748
source $P/python_env/bin/activate
cd $R/out_$J || exit 3
ionice -c3 nice -n 15 python -u $D/reduce748.py profile_log_device.csv . $J > reduce.log 2>&1; rc=$?
tail -3 reduce.log
echo "[post748] $J reduce rc=$rc"
exit $rc
