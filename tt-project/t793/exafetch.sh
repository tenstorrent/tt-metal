#!/bin/bash
# t793: end exabox run t793-e1-1127T095047 (its 10 min jobs cannot finish a 6 s cell: update of 04:57 PST 11-27) and
# bring its finished cell here: cancel by the wrapper's own route (driver by pid, jobs by id), fetch, merge into
# out_exa (the layout table793alt.py reads). Safe to run twice.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t793; X=$P/exabox; R=/home/smarton/fasth3/data/t793
RUN=t793-e1-1127T095047
$X/submit.sh cancel $RUN; echo "cancel rc=$?"
for i in 1 2 3; do out=$($X/submit.sh fetch $RUN 2>&1 | tail -1) && [ -d "$out/out" ] && break; sleep 60; done
[ -d "$out/out" ] || { echo "fetch brought no out/ ($out)"; exit 1; }
mkdir -p $R/out_exa && cp -a $out/out/. $R/out_exa/
ids=$(ls $out/job-*.rc 2>/dev/null | sed 's/.*job-//; s/\.rc//' | sort -n | paste -sd,)
echo "e1 run=$RUN cancelled after jobs=$ids node=$(ls $out/node-*.txt 2>/dev/null | sed 's/.*node-//; s/\.txt//' | paste -sd+) cells_done=$(ls $R/out_exa/*/*/done 2>/dev/null | wc -l) $(TZ=America/Los_Angeles date '+%m-%d %H:%M PST')" >> $D/exa.results
$X/submit.sh jobs > /dev/null 2>&1 || true
echo 0 > $D/exa.done
echo "fetched to $out"
