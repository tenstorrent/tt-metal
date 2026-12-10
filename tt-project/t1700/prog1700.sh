#!/bin/bash
# prog1700.sh <rc file>...: reports each new result file of task 1700's detached jobs as a result (ttp progress report),
# so obligation o569 stays on time while the worker is away. A result = a VBench log with a VB line, or a RULE table or
# second-scene rows file written by the chain's pic stage. Ends once every rc file named exists, or after WAIT1700P (4 h).
set -u
P=/home/smarton/fasth3/data/t1700/post
HERE=$(cd "$(dirname "$0")" && pwd); G=$(git -C "$HERE" rev-parse --show-toplevel) || exit 1
t0=$(date +%s); last=
count() {
  v=$(grep -l '^VB ' "$P"/vb/*.log 2> /dev/null | wc -l)
  r=$(find "$P" -maxdepth 1 -name 'RULE-*.txt' -newermt "@$t0" 2> /dev/null | wc -l)
  b=$(find "$P" -maxdepth 2 -path '*fl1700d-*' -name '*.txt' -newermt "@$t0" 2> /dev/null | wc -l)
  echo "$v VBench rows with a VB line, $r rule tables and $b second-scene row files written since the watch began"
}
while :; do
  now=$(count)
  if [ "$now" != "$last" ] && [ -n "$last" ]; then
    "$G/tt-project/harness/bin/ttp" progress report result --key t1700-rows "$now"
    echo "$(TZ=America/Toronto date '+%H:%M:%S') EST prog: $now"
  fi
  last=$now
  all=1; for f in "$@"; do [ -e "$f" ] || all=0; done
  [ $all = 1 ] && { echo "prog: every job ended"; exit 0; }
  [ $(($(date +%s) - t0)) -ge "${WAIT1700P:-14400}" ] && { echo "prog: the watch ran out"; exit 0; }
  sleep 60
done
