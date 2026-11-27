#!/bin/bash
# wait789.sh: retry_when for t789's exabox runs (read-only). Exit 0 once submit789.sh ended and every run it
# recorded has ended (whatever the outcome), 1 while one is queued or running, 255 while the exabox alias is down.
cd /home/smarton/fasth3/tt-metal || exit 2
D=/home/smarton/fasth3/data/t789
[ -f $D/exa.submitted ] || { echo "t789: submit789.sh still running"; exit 1; }
rc=0
while read -r tag run; do
  [ -n "$run" ] || continue
  tt-project/exabox/submit.sh status $run > /dev/null 2>&1 < /dev/null; s=$?
  case $s in 0) echo "t789: $tag $run ended";; 1) echo "t789: $tag $run queued or running"; rc=1;;
    *) echo "t789: $tag $run: exabox alias down"; exit 255;; esac
done < $D/exa.runs
[ -s $D/exa.runs ] || echo "t789: submit789.sh ended with no run: read $D/sub-*.log"
exit $rc
