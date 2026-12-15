#!/bin/bash
# Task 1923: fetch the exported clips (export1923.py on yyz2-d30u08) over the shared copy route, one rsync at a
# time, seed 42 first, the 0.10 sharpen copies last; after each batch the rows of rows1923.py (S, F, F23) for the
# clips that are in. A rerun goes on where the last one stopped.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal
TTP=$R/tt-project/harness/bin/ttp
S=yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1923/out/export
D=/home/smarton/fasth3/data/t1923/clips
mkdir -p $D
for pat in '*-s42-u00.mp4' '*-s42-u25.mp4' '*-u00.mp4' '*-u25.mp4' '*-u10.mp4'; do
  for try in 1 2; do
    timeout 1500 $TTP copy -- rsync -a --partial-dir=.part -e "ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=15" \
      --include "$pat" --include export.log --exclude '*' $S/ $D/
    rc=$?
    echo "fetch1923 $pat try $try rc $rc clips $(ls $D/*.mp4 2> /dev/null | wc -l) at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
    [ $rc = 0 ] && break
  done
  $R/tt-project/harness/bin/fasth3-cpu $R/python_env/bin/python $R/tt-project/t1923/rows1923.py $D
  echo "fetch1923 rows $(wc -l < $D/measures.jsonl 2> /dev/null) after $pat"
done
[ "$(ls $D/*.mp4 2> /dev/null | wc -l)" = 54 ] && [ "$(wc -l < $D/measures.jsonl)" = 54 ]
