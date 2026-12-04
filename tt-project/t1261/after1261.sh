#!/bin/bash
# after1261.sh    (CPU only; started detached beside the chain)
# Waits for chain1261 to end (its .done file), then exports the job's lossless frames as the served stream recipe,
# measures them and cuts the stills and pairs (measure1261.py all, through fasth3-cpu), and files one note with the
# first rows. It reads no time figure and prints none. The verdict by RULE.txt is not made here: a worker reads the
# stills. It deletes nothing.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
D=$P/t1261
DONE=$D/chains/chain1261.done
OUT=/home/smarton/fasth3/private/lightx2v-10eros/refine
LOG=$D/chains/after1261.log
ttp() { "$P/harness/bin/ttp" "$@"; }
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
n=0
while [ ! -e "$DONE" ]; do
  n=$((n + 1)); [ $n -le 1200 ] || { echo "after1261: no end of the chain after 20 h" | tee -a "$LOG"; exit 11; }
  sleep 60
done
rc=$(cat "$DONE" 2>/dev/null || echo "?")
echo "after1261 $(now): the chain ended with $rc" | tee -a "$LOG"
ttp progress report result --key after1261-chain "chain1261 ended with $rc at $(now); the measures start" > /dev/null 2>&1 || true
m=0
"$P/harness/bin/fasth3-cpu" /home/smarton/fasth3/tt-metal/python_env/bin/python -I "$D/measure1261.py" all >> "$LOG" 2>&1 || m=$?
echo "after1261 $(now): measure1261.py all ended with $m" | tee -a "$LOG"
rows=$(grep -cE '^== [abc]:' "$OUT/rows-refine.txt" 2> /dev/null || true)
ttp progress report result --key after1261-rows "measure1261.py all ended with $m at $(now): ${rows:-0} arm rows in $OUT/rows-refine.txt" > /dev/null 2>&1 || true
ttp note "task #1261 after-job $(now): chain ended with $rc, measures ended with $m, ${rows:-0} arm rows in $OUT/rows-refine.txt; the stills wait to be read by RULE.txt" > /dev/null 2>&1 || true
exit $m
