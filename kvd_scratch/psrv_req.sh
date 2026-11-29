#!/bin/bash
# usage: psrv_req.sh '<json>': submit, wait for the result (or the server's exit), print it
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
D=$S/psrv; id=$(date +%s%N)
echo "$1" > $D/req_$id.tmp && mv $D/req_$id.tmp $D/req_$id.json
until [ -f $D/res_$id.txt ] || grep -q "^EXIT=" $S/psrv.log 2>/dev/null; do sleep 2; done
cat $D/res_$id.txt 2>/dev/null || { echo "server exited:"; grep -E "Error|error|FAILED|EXIT=" $S/psrv.log | tail -15; }
