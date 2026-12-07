#!/bin/bash
# watchc1442.sh <rc file of seqc1442>: the CPU post steps behind the chains of seqc1442.sh. Chain cC3 (arm L3) ended:
# postc1442.sh; chain cC1 (Ls, Lf) ended: postb1442.sh; the sequencer ended: both again and, when arm H left a clip,
# post1442.sh. Each writes its marker under the results folder's log/ for probec1442.sh. Measures and exports only: no
# row is quoted from it before the looks at the crops and diff videos.
#   ttp detach watchc1442 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1442/watchc1442.sh <rc file>
set -u
D=/home/smarton/fasth3/tt-metal/tt-project/t1442; R=/home/smarton/fasth3/private/eros-adapters; DD=/home/smarton/fasth3/data/t1442
RC=${1:?rc file of the sequencer}
mkdir -p "$R/log"
end=$(( $(date +%s) + 6 * 3600 ))
while [ "$(date +%s)" -lt $end ]; do
    if [ -e "$D/cC3.done" ] && [ ! -e "$R/log/post-cC3.done" ]; then
        bash "$D/postc1442.sh" > "$R/log/postc-run.out" 2>&1; echo "rc $? $(TZ=America/Los_Angeles date)" > "$R/log/post-cC3.done"
    fi
    if [ -e "$D/cC1.done" ] && [ ! -e "$R/log/post-cC1.done" ]; then
        bash "$D/postb1442.sh" > "$R/log/postb-run.out" 2>&1; echo "rc $? $(TZ=America/Los_Angeles date)" > "$R/log/post-cC1.done"
    fi
    if [ -e "$RC" ]; then
        bash "$D/postc1442.sh" > "$R/log/postc-run.out" 2>&1; a=$?
        bash "$D/postb1442.sh" > "$R/log/postb-run.out" 2>&1; b=$?
        h=-
        if ls "$DD"/out/H/H-ex4fl-10-f8-eu-s4[234].json > /dev/null 2>&1; then bash "$D/post1442.sh" > "$R/log/post-run.out" 2>&1; h=$?; fi
        echo "rc L3 $a one-switch $b H $h $(TZ=America/Los_Angeles date)" > "$R/log/post-c.done"; exit 0
    fi
    sleep 30
done
echo "watchc1442: 6 h passed without the sequencer's rc file"; exit 3
