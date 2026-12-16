#!/bin/bash
# Task 1971: second read of the jobs whose cells lack rows or device VBench lines, once the chains and their own
# readers have ended (the Beanfield route cut the copies to yyz2-c31u02 from about 11:22 PST 12-16).
# after-job.sh skips what is already read or scored. bash reread.sh <run dir> <wait-for rc name> ... -- <job> ...
R=$1; shift; D=/home/smarton/fasth3/data/t1971
W=(); while [ "$1" != -- ]; do W+=("$1"); shift; done; shift
cd /home/smarton/fasth3/tt-metal || exit 1
for w in "${W[@]}"; do while [ ! -s "$R/$w.rc" ]; do sleep 30; done; done
open() {  # 0 while job $1 has a cell with no rows or judge file, or a clip with no VBench line
  local O=$D/out/$1 c f
  for c in $(ls $O | sed -n 's/^clip-\(.*\)-off-s[0-9]*\.mp4$/\1/p' | sort -u); do
    [ -s $D/read/$c/rows-$c.jsonl ] && [ -s $D/read/$c/judge-$c.txt ] || return 0
  done
  for f in $O/clip-*.mp4; do
    f=${f##*/clip-}; grep -qs '^VB ' $D/score/$1-${f%.mp4}.log || return 0
  done
  return 1
}
for pass in $(seq 1 40); do
  left=0
  for j in "$@"; do
    ls $D/out/$j 2> /dev/null | grep -q '^clip-' || continue
    open $j || continue
    echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') pass $pass: $j"
    bash tt-project/t1971/after-job.sh $j; open $j && left=1
  done
  [ $left = 0 ] && { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') all read"; exit 0; }
  sleep 180
done
echo "reread: jobs still open after 40 passes"; exit 1
