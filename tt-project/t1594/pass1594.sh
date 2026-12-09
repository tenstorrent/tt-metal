#!/bin/bash
# FastH3 task 1594: the wait's on_pass_cmd. The follower (finish1594.sh) has ended: when it wrote the hand-off
# ($D/RESULT.json, status done), hand it over as this wake's result and exit 0, so no model run is spent on it.
# Anything else: print the follower's log tail and exit 1, which wakes a worker to judge it.
D=/home/smarton/fasth3/data/t1594
LOG=/home/smarton/fasth3/tt-metal/tt-project/state/runs/6071/finish1594.log
if [ -s $D/RESULT.json ] && grep -aq 'FINISH_OK' $LOG 2> /dev/null && python3 -c '
import json, sys
r = json.load(open(sys.argv[1])); assert r["status"] == "done" and r["message"] and len(r["cells"]) == 4' $D/RESULT.json; then
  [ -n "${TTP_RESULT:-}" ] || { echo "PASS_NO: TTP_RESULT is not set"; exit 1; }
  cp $D/RESULT.json "$TTP_RESULT.new" && mv "$TTP_RESULT.new" "$TTP_RESULT" && { echo "PASS_OK: hand-off written to $TTP_RESULT"; exit 0; }
fi
echo "PASS_NO: the follower did not end with a hand-off; its log's tail:"
tail -n 45 $LOG 2> /dev/null | cut -c1-400
exit 1
