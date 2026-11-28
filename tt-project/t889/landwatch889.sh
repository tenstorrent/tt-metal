#!/bin/bash
# t889: wait for the detached `ttp push` (push.marker) to end; if it pushed, write the landing records at
# once (after889.sh: notes, gap row, superseded 840, report) and one `landed:` note. Model-free.
# Exit 0: landed and recorded. 4: the push ended without pushing (its log tail is printed). 2: no marker.
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t889; B=$P/tt-project/harness/bin
M=$(cat $D/push.marker 2>/dev/null); [ -n "$M" ] || { echo "no push.marker"; exit 2; }
while :; do
  $B/ttp push --result "$M" >/dev/null 2>&1; rc=$?
  case $rc in 1|75|255) sleep 10 ;; *) break ;; esac
done
$B/ttp push --result "$M" --pushed; rc=$?
echo "push ended $(TZ=America/Los_Angeles date '+%H:%M:%S %Z'): --pushed rc=$rc"
[ $rc -eq 0 ] || { tail -40 "${M%.json}.log"; exit 4; }
out=$(bash $D/after889.sh 2>&1); arc=$?; echo "$out"
[ $arc -eq 0 ] || exit $arc
line=$(echo "$out" | grep -m1 '^landed: ')
[ -e $D/after.landed ] || { [ -n "$line" ] && $B/ttp note "$line (t889; live only once sulphur deploys with a rebuild)" && touch $D/after.landed; }
exit 0
