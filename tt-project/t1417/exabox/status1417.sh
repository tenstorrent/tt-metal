#!/bin/bash
# task 1417: prints the state of one arm on exabox (read-only): the job's rc line, kept forwards, block checkpoint, markers, log lines
T=/data/smarton/fasth3/t1417; key=$1; id=${2:-}
[ -n "$id" ] && echo "rc: $(cat $T/jobs/$key/job-$id.rc 2> /dev/null | tr '\n' ' ')"
cd $T/ref/$key 2> /dev/null || { echo "sig: none"; exit 0; }
echo "sig: kept=$(ls p?-fwd-[0-9].json 2> /dev/null | wc -l) blk=$(cat ./*-blk.json 2> /dev/null | tr -d '\n ' | cut -c1-260) done=$(ls p1-done.json p2-done.json frames.json done.json 2> /dev/null | tr '\n' ',')"
[ -e done.json ] && echo WHOLE
echo "fwd: $(grep -H -o '"seconds": [0-9.]*' p?-fwd-[0-9].json 2> /dev/null | tr '\n' ' ')"
grep -h 'computed in\|loaded in\|text encoded\|pdd\|Traceback\|Error\|goes on\|left for\|kept after\|decoded' run.log | tail -8 | cut -c1-240
