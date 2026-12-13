#!/bin/sh
# task 1764, on blx04, detached: waits for the first read job's rc file (t1764reads.rc in the run folder given). If it
# ended with 0 and its log has the end line, nothing more; if its lock wait ran out (or it failed), the hiss and fair
# detail read of task 1757's 12 clips runs once more with a longer lock wait. Output: stdout (the caller's log).
#   reads-again1764.sh <run folder>
R=${1:?run folder}
cd /home/smarton/fasth3/tt-metal || exit 2
i=0
while [ ! -e "$R/t1764reads.rc" ] && [ $i -lt 240 ]; do sleep 15; i=$((i + 1)); done
rc=$(cat "$R/t1764reads.rc" 2> /dev/null)
if [ "$rc" = 0 ] && grep -q '^READS-END hedgehog' "$R/t1764reads.log"; then echo "reads-again1764: the first read ended with 0"; exit 0; fi
echo "reads-again1764: the first read ended with ${rc:-no rc}: once more, $(TZ=America/Los_Angeles date '+%H:%M PST')"
exec tt-project/harness/bin/ttp lock --cpu --timeout 3600 yyz2-c21u08 -- tt-project/t1764/reads1764.sh hedgehog
