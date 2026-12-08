#!/bin/bash
# t1488: retry_when of the push wait. Exit 1 while the detached ttp push of the current cell still runs or is queued,
# 0 once it ended either way (after1488.sh, the on_pass_cmd, tells landed from failed). Read-only.
P=/home/smarton/fasth3/tt-metal; S=/home/smarton/fasth3/data/t1488/land; TTP=$P/tt-project/harness/bin/ttp
if [ -s $S/landed-10s.sha ]; then st=15s; else st=10s; fi
M=$S/push-$st.marker
[ -s $M ] || { echo "t1488: no push of the Flash $st cell is recorded"; exit 0; }
$TTP push --result "$(cat $M)" >/dev/null 2>&1; rc=$?
[ $rc = 1 ] && { echo "t1488: waits on its push of the Flash $st first + last cell to ltx-rt"; exit 1; }
echo "t1488: the push of the Flash $st first + last cell ended (probe rc $rc)"; exit 0
