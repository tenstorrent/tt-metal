#!/bin/bash
# watchb1442.sh: runs postb1442.sh (CPU only: export, diff videos, flicker, pulse, crops, table) when chain cB1 has
# ended and again when the sequencer seqb1442 has ended, so a wake only has to look and post. Started detached
# (ttp detach watchb1442 --idle-ok ...); it starts no device job and stops nothing. Markers: post-cB1.done and
# post-b.done under the results folder's log/.
set -u
D=/home/smarton/fasth3/tt-metal/tt-project/t1442; R=/home/smarton/fasth3/private/eros-adapters
RC=${1:?rc file of the sequencer}
end=$(( $(date +%s) + 4 * 3600 ))
while [ "$(date +%s)" -lt $end ]; do
    if [ -e "$D/cB1.done" ] && [ ! -e "$R/log/post-cB1.done" ]; then
        bash "$D/postb1442.sh" > /dev/null 2>&1; echo "rc $? $(date)" > "$R/log/post-cB1.done"
    fi
    if [ -e "$RC" ]; then
        bash "$D/postb1442.sh" > /dev/null 2>&1; echo "rc $? $(date)" > "$R/log/post-b.done"; exit 0
    fi
    sleep 30
done
echo "watchb1442: 4 h passed without the sequencer's rc file"; exit 3
