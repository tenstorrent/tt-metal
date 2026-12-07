#!/bin/bash
# task 1446: state of a seed's CPU reference render on a Beanfield box (read-only): forwards kept, DONE, node, the last
# block row, the detached job's exit code, whether the runner lives, the log's timing and error lines.  status1446.sh SEED
T=$(cd "$(dirname "$0")/.." && pwd); S=${1:-44}; O=$T/ref-s$S
echo "sig: fwd=$(ls $O/forward[0-9][0-9].pt 2> /dev/null | wc -l) done=$([ -e $O/DONE ] && echo 1 || echo 0) frames=$(ls $O/frames 2> /dev/null | wc -l) node=$(cat $O/node 2> /dev/null) setup=$([ -e $T/setup.ok ] && echo 1 || echo 0)"
J=${2:-$(ls -d $T/detach* 2> /dev/null | sort | tail -n 1)}
echo "job: $(cat $J/bean-s$S.rc 2> /dev/null | head -1 | cut -c1-20)"
p=$(head -1 $O/pid 2> /dev/null); [ -n "$p" ] && [ -d /proc/$p ] && echo "alive: 1" || echo "alive: 0"
echo "blk: $(grep -h '"stage": "block"' $O/progress.jsonl 2> /dev/null | tail -1 | cut -c1-200)"
echo "fwd: $(grep -h -o 'forward [0-9]*: [0-9.]* min; timesteps [^;]*' $O/run.log 2> /dev/null | tr '\n' '|' | cut -c1-900)"
grep -h 'loaded in\|equal\|differs\|block progress\|chunked attention\|Traceback\|Error\|Killed\|read back\|lossless frames' $O/run.log 2> /dev/null | tail -8 | cut -c1-240
tail -n 3 $J/bean-s$S.log 2> /dev/null | cut -c1-240
