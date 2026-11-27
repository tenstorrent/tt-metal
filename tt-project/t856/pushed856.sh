#!/bin/bash
# t856 probe (read-only): the detached push that push856.sh started. Exit 0: landed (or ltx-rt already had the head).
# 1: still running. 3: it ended without pushing. 2: no push was recorded.
D=/home/smarton/fasth3/tt-metal/tt-project/t856; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
[ -s $D/push.already ] && { echo "t856: ltx-rt already had the head ($(cat $D/push.already))"; exit 0; }
[ -s $D/push.marker ] || { echo "t856: no push recorded in $D/push.marker"; exit 2; }
$TTP push --result "$(cat $D/push.marker)" --pushed; rc=$?
echo "t856: waiting for the detached push $(basename "$(cat $D/push.marker)") to land on ltx-rt (probe rc $rc)"
exit $rc
