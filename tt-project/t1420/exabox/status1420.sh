#!/bin/bash
# task 1420: state of a seed's CPU reference render on exabox (read-only): forwards kept, DONE, node, the last block row,
# the job's rc file, the log's timing and error lines.   status1420.sh SEED [JOBID]
T=/data/smarton/fasth3/t1420; S=${1:-44}; id=${2:-}; O=$T/ref-s$S
echo "sig: fwd=$(ls $O/forward[0-9][0-9].pt 2> /dev/null | wc -l) done=$([ -e $O/DONE ] && echo 1 || echo 0) frames=$(ls $O/frames 2> /dev/null | wc -l) node=$(cat $O/node 2> /dev/null)"
[ -n "$id" ] && echo "rc: $(cat $T/jobs/s$S/job-$id.rc 2> /dev/null | tr '\n' ' ')"
echo "blk: $(grep -h '"stage": "block"' $O/progress.jsonl 2> /dev/null | tail -1 | cut -c1-200)"
echo "fwd: $(grep -h -o 'forward [0-9]*: [0-9.]* min; timesteps [^;]*' $O/run.log 2> /dev/null | tr '\n' '|' | cut -c1-900)"
grep -h 'loaded in\|equal\|differs\|block progress\|chunked attention\|Traceback\|Error\|Killed\|read back\|lossless frames' $O/run.log 2> /dev/null | tail -8 | cut -c1-240
