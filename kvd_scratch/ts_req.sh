#!/bin/bash
# ts_req.sh <json>: run a request on the kvd test server, print the result
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
Q=$S/tsq; id=$(date +%s%N)
cp $1 $Q/req_$id.json.tmp && mv $Q/req_$id.json.tmp $Q/req_$id.json
for i in $(seq 1 7200); do [[ -f $Q/res_$id.txt ]] && { cat $Q/res_$id.txt; exit 0; }; grep -q "EXIT=" $S/ts_server.log 2>/dev/null && { echo SERVER_DIED; cat $Q/partial.txt 2>/dev/null; exit 1; }; sleep 0.5; done
echo TIMEOUT
