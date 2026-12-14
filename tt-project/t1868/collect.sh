#!/bin/bash
# collect.sh r2 <arm>... | r3 | r4: task 1868, fetch a row group's result rows from yyz2-d30u08 (rows only, no clips)
# and print them compactly, with the kit's QUIET row.
T=/mnt/raid/smarton/fasth3-d30u08; D=/home/smarton/fasth3/data/t1868; R=/home/smarton/fasth3/tt-metal
B=yyz2-d30u08; SSH="timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 $B"
get() { mkdir -p "$(dirname "$2")"; $SSH "cat $1" > "$2.new" 2> /dev/null && [ -s "$2.new" ] && mv "$2.new" "$2" || { rm -f "$2.new"; echo "no $1"; }; }
case $1 in
  r2) shift; for a in "$@"; do get $T/t1868/r2/out/tree-bd5ff4ccf50e/$a/results.jsonl $D/r2/$a/results.jsonl; done
    python3 -I $R/tt-project/t1868/read-r2.py $D/r2 "$@" | cut -c1-800 ;;
  r3) get $T/t1856/out/r3a/results.jsonl $D/r3a/results.jsonl; get $T/t1868/jobs/r3a.clips $D/r3a/r3a.clips
    $SSH "grep -a -E 'A1783 (kept|FAIL|skip)|Traceback|Error' $T/jobs/r3a/run-card.log | cut -c1-200" > $D/r3a/run-card.grep 2> /dev/null
    wc -l < $D/r3a/results.jsonl; grep -c 'A1783 kept' $D/r3a/run-card.grep
    git -C $R show a9c689457069:tt-project/t1856/rows1856.py | python3 -I - $D/r3a/results.jsonl 2>&1 | cut -c1-600 | tail -n 12 ;;
  r4) for a in tw s7; do get $T/t1868/r4/out/A-fl/$a/results.jsonl $D/r4/out/A-fl/$a/results.jsonl; get $T/t1868/r4/out/A-fl/marks-$a.txt $D/r4/out/A-fl/marks-$a.txt; done
    $SSH "cd $T/t1868/r4/out/A-fl && grep -a -c 'Cache does not exist' run-*.log; grep -a -h 'denoise breakdown' run-*.log | cut -c1-200 | tail -n 8"
    $R/python_env/bin/python -I $R/tt-project/t1857/read1857.py $D/r4/out A-fl tw,s7 2>&1 | cut -c1-700 | tail -n 14 ;;
esac
$SSH "tail -n 1 $T/quiet/rows.log | cut -c1-420; cat /proc/loadavg | cut -c1-16"
