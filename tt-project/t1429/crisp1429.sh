#!/bin/bash
# t1429: the thin-line rows (crisp.py version 2, band c; coordinator update 05:30 PST 12-07) and task 1430's dip row
# for the hedgehog clips of a chain, after that chain's post step. Usage: crisp1429.sh <chain>:<arms list name>...
# (the arms list is post/crops/<name>.arms, written by the post step). One CPU process, through fasth3-cpu.
set -u
P=/home/smarton/fasth3/data/t1429/post; T=/home/smarton/fasth3/tt-metal/tt-project
for ck in "$@"; do
  c=${ck%%:*}; a=${ck##*:}
  while [ ! -e $P/done-$c ]; do sleep 60; done
  A=$P/crops/$a.arms; O=$P/crisp-$a.jsonl
  [ -s "$A" ] || { echo "$ck: no arms list $A"; continue; }
  if [ ! -s "$O" ]; then
    rm -f "$O.part"
    $T/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I /home/smarton/fasth3/private/sharp-chili/crisp.py \
      /home/smarton/chat-run/chili/ex4-first.jpg "$O.part" $(tr '|' ' ' < "$A") && mv "$O.part" "$O"
  fi
  [ -s "$O" ] && python3 $T/t1429/crisprows.py "$O" > $P/CRISP-$a.txt
  echo "$ck: $(wc -l < "$O" 2>/dev/null || echo 0) clips $(TZ=America/Los_Angeles date '+%H:%M PST')"
done
