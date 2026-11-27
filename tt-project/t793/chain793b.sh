#!/bin/bash
# t793 follow-on: waits for chain793 (s1.plan) to end, then runs chain793.sh on s2.plan, so two t793 chains never
# submit at once. While it waits it rewrites table.md after each finished s1 job. A device-fault stop of s1
# (s1.safety_stop) ends it without starting s2.
D=$(cd "$(dirname "$0")" && pwd); RC1=/home/smarton/fasth3/tt-metal/tt-project/state/runs/3005/chain793.rc
echo $$ > $D/chain793b.pid
table() { python3 $D/table793.py > $D/table.md.tmp 2>/dev/null && mv $D/table.md.tmp $D/table.md; }
n=$(wc -l < $D/s1.results 2>/dev/null || echo 0)
while [ ! -e $D/s1.done ] && [ ! -e $RC1 ]; do
  sleep 60
  m=$(wc -l < $D/s1.results 2>/dev/null || echo 0)
  [ "$m" = "$n" ] || { n=$m; table; }
done
table
if [ -e $D/s1.safety_stop ]; then echo 99 > $D/s2.done; exit 0; fi
rc=0; bash $D/chain793.sh $D/s2.plan || rc=$?
table
exit $rc
