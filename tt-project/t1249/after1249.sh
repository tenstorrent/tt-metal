#!/bin/bash
# after1249.sh: waits for chain1249 to end (its .done file), then exports and measures the clips it kept
# (post1249.sh, on the host, through fasth3-cpu) and files the first rows as one progress note. Started detached
# (ttp detach) so the rows exist when the task's next run starts. No device work here.
set -o pipefail
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project/t1249; X=/home/smarton/fasth3/private/stream-split
n=0
while [ ! -e $P/chain1249.done ]; do
  n=$((n + 1)); [ $n -le 720 ] || { echo "AFTER1249 chain1249 not done after 4 h: nothing measured"; exit 9; }
  sleep 20
done
echo "AFTER1249 chain1249 done rc=$(cat $P/chain1249.done) $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
tail -3 $P/chain1249.results 2>/dev/null
rc=0
$G/tt-project/harness/bin/fasth3-cpu bash $P/post1249.sh all || rc=$?
echo "AFTER1249 post rc=$rc $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
if [ -s $X/rows/rows-split.json ]; then
  T1249_X=$X $G/python_env/bin/python -I $P/measure1249.py brief > $X/rows/brief.txt 2> $X/rows/brief.err \
    && [ -s $X/rows/brief.txt ] && ttp note "$(cat $X/rows/brief.txt)" || echo "AFTER1249 no first-rows note (see $X/rows/brief.err)"
fi
exit $rc
