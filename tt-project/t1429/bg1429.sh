#!/bin/bash
# t1429: the background-stability row (t990/bgstab.py; coordinator update 06:50 PST 12-07) of each arm against the
# served arm S of the same job and noise, after that chain's post step.
# Usage: bg1429.sh <chain>:<arms list name>[:<arm regex>]...   (arms list: post/crops/<name>.arms)
set -u
P=/home/smarton/fasth3/data/t1429/post; T=/home/smarton/fasth3/tt-metal/tt-project
mkdir -p $P/bgviz
for ck in "$@"; do
  IFS=: read -r c a re <<< "$ck"; re=${re:-.*}
  while [ ! -e $P/done-$c ]; do sleep 60; done
  A=$P/crops/$a.arms
  [ -s "$A" ] || { echo "$ck: no arms list $A"; continue; }
  S=$(tr '|' '\n' < "$A" | sed -n 's/^S=//p' | head -1)
  [ -n "$S" ] || { echo "$ck: no S clip"; continue; }
  tr '|' '\n' < "$A" | grep -v '^S=' | grep -E "^($re)=" | while IFS== read -r arm clip; do echo "$a:$arm $S $clip"; done > $P/bg-$a.pairs
  $T/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python $T/t990/bgstab.py --pairs $P/bg-$a.pairs \
    --out $P/bg-$a.jsonl --viz $P/bgviz > /dev/null
  python3 $T/t1429/bgrows.py $P/bg-$a.jsonl > $P/BG-$a.txt
  echo "$ck: $(wc -l < $P/bg-$a.jsonl 2>/dev/null || echo 0) pairs $(TZ=America/Los_Angeles date '+%H:%M PST')"
done
