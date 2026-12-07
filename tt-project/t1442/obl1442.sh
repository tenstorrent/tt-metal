#!/bin/bash
# t1442: one obligation progress line (o569) if no wake has judged arm L3 within <seconds, default 6000>:
# model-free, the state read from the chains' own files. Launch:
#   ttp detach obl1442 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1442/obl1442.sh
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1442; R=/home/smarton/fasth3/private/eros-adapters
end=$(( $(date +%s) + ${1:-6000} ))
while [ "$(date +%s)" -lt $end ]; do [ -e $R/log/judged-cC3 ] && exit 0; sleep 60; done
s=""
for c in cC3 cC1 cC2 cH2; do
    if [ -e $D/$c.done ]; then s="$s $c ended rc $(cat $D/$c.done);"
    elif [ -e $D/$c.log ]; then s="$s $c: $(tail -n 1 $D/$c.log | cut -c1-110);"; fi
done
$P/harness/bin/ttp obligation progress o569 "$(TZ=America/Los_Angeles date '+%H:%M PST'): chains on the blx04 broker:$s rows follow each job's post step"
