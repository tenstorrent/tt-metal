#!/bin/bash
# Task 1971: the CPU rescore lists one after another, each started only while the scoring route's own probe passes
# (the Beanfield route went down at about 11:22 PST 12-16 and no exabox node was listed: route none, exit 75).
# A list is done when each of its logs holds a 'VB ' line; a pass that leaves clips is tried again after 3 min.
# bash rescore.sh <list> [<list> ...]
cd /home/smarton/fasth3/tt-metal || exit 1
left() { awk '{print $NF}' "$1" | while read -r f; do grep -qs '^VB ' "$f" || echo x; done | wc -l; }
for pass in $(seq 1 60); do
  open=0
  for l in "$@"; do
    n=$(left "$l"); [ "$n" = 0 ] && continue
    open=1
    timeout 90 tt-project/harness/bin/fasth3-score-bean up > /dev/null 2>&1 || break
    echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') pass $pass: $l, $n clips left"
    tt-project/harness/bin/fasth3-score --list "$l"; echo "score exit $?"
    [ "$(left "$l")" = 0 ] || break
  done
  [ $open = 0 ] && { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') all lists scored"; exit 0; }
  sleep 180
done
echo "rescore: clips still left after 60 passes"; exit 1
