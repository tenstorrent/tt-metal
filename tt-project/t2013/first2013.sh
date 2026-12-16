#!/bin/bash
# task 2013: the first read-only check of the listed folders, run once the route answers (changes nothing on the box).
# output: /home/smarton/fasth3/data/t2013/chk-first.txt
cd "$(dirname "$0")" || exit 2
L=/mnt/raid/smarton/fasth3-c21u08
O=/home/smarton/fasth3/data/t2013; mkdir -p "$O"
TMO=280 ./run2013.sh check $L/t924 $L/out $L/t1757 $L/t1686 $L/t1712 $L/cpu1917 $L/t1700 $L/build-f1d42f712847 \
  > "$O/chk-first.txt.part" 2>&1
echo "rc=$? $(TZ=America/Los_Angeles date '+%H:%M %Z %m-%d')" >> "$O/chk-first.txt.part"
mv "$O/chk-first.txt.part" "$O/chk-first.txt"
