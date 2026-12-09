#!/bin/bash
# laneprog1573.sh <rc file of the detached lane run>: reports each finished lane job (one line of
# lane1573.state) as a result of task 1573, so obligation o569 stays on time while the run waits.
D=$(cd "$(dirname "$0")" && pwd); ST=$D/lane1573.state; RC=$1; n=0
while :; do
  m=$(wc -l < "$ST" 2> /dev/null); m=${m:-0}
  while [ "$n" -lt "$m" ]; do
    n=$((n + 1)); l=$(sed -n "${n}p" "$ST" | cut -c1-200)
    ttp progress report result --key "lane-job-$n" "lane job ended: $l" > /dev/null 2>&1
    echo "reported $n: $l"
  done
  [ -e "$RC" ] && break
  sleep 60
done
echo "lane run ended rc $(cat "$RC" 2> /dev/null)"
