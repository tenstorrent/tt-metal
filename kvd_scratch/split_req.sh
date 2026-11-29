#!/bin/bash
# usage: split_req.sh <json file>: queue a request to the split server, wait for its result, print it
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
Q=$S/splitq; id=$(date +%s%N)
cp $1 $Q/req_$id.json.tmp && mv $Q/req_$id.json.tmp $Q/req_$id.json
for i in $(seq 1 3600); do [[ -f $Q/res_$id.txt ]] && { cat $Q/res_$id.txt; exit 0; }; grep -q "EXIT=" $S/split_server.log 2>/dev/null && { echo SERVER_DIED; tail -30 $S/split_server.log; exit 1; }; sleep 1; done
echo TIMEOUT
