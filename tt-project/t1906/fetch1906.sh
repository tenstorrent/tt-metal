#!/bin/bash
# tt-project/t1906/fetch1906.sh [job ...]: after the chain, copy each job's rows of both device parameter sets from
# yyz2-d30u08 (CPU-only copies of small jsonl files and the per-set logs) and write the reader's table to out/READ-<job>.txt. Safe to rerun.
set -u
K=/home/smarton/fasth3/tt-metal/tt-project/t1906 BOX=yyz2-d30u08 T=/mnt/raid/smarton/fasth3-d30u08/t1906
[ $# -gt 0 ] || set -- er3 vo3 fl3
for j in "$@"; do
  for s in proposed serving; do
    mkdir -p "$K/out/$j-$s"
    timeout 60 scp -q -o BatchMode=yes -o ConnectTimeout=12 "$BOX:$T/out/$j-$s/*.jsonl" "$K/out/$j-$s/" || echo "fetch1906: $j-$s: no rows copied (code $?)"
  done
  mkdir -p "$K/jobs"
  timeout 60 scp -q -o BatchMode=yes -o ConnectTimeout=12 "$BOX:$T/jobs/$j-*.log" "$K/jobs/" || echo "fetch1906: $j: no logs copied (code $?)"
  timeout 30 ssh -n -o BatchMode=yes -o ConnectTimeout=12 $BOX "echo rc \$(cat $T/rc/$j 2> /dev/null)" > "$K/out/BOX-$j.txt" 2>&1
  python3 -I "$K/read1906.py" "$K/out/$j-proposed/results.jsonl" "$K/out/$j-serving/results.jsonl" proposed > "$K/out/READ-$j.txt" 2>&1
  echo "fetch1906: $j: $(wc -l < "$K/out/READ-$j.txt") lines in out/READ-$j.txt, rows proposed $(grep -c . "$K/out/$j-proposed/results.jsonl" 2> /dev/null) serving $(grep -c . "$K/out/$j-serving/results.jsonl" 2> /dev/null)"
done
