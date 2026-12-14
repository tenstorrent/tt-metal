#!/bin/bash
# Task 1759: exit 0 once the serving project (sulphur) has voice rows to read, 1 while not. Read only, model-free.
# Rows come from its task 10744's driver, run 33364 (vr/vr2.sh): legs through a box's serving worker, rows in
# runs/33364/vr/rows.jsonl. Passes on: a reply naming our note 47c67a735ecb116d, a note on the voice rows,
# new rows in that file (rows-check.py), the driver's end, its task 10744 ending or moving to another run folder.
# Also 0 once LATE has passed (then: read its driver state, no second ask).
AFTER="--after e4a5316811038be3 --after 642319252cb3a092 --after 0a2999830b360b92"
T0=1797203040     # the serving project's note 19850624f2ff5b9a, 15:03 PST 12-13 (the newest one read)
LATE=1797222600   # 20:30 PST 12-13 (its driver starts no leg after 20:00 PST)
READ="blx04:lx=3 end"        # sets already read, for rows-check.py: "<box>:<tag>=<N>" (tag lx or em) and "end"
RUN=33364
HERE=$(dirname "$0")
ttp ack-wait probe --from sulphur --hash 47c67a735ecb116d $AFTER --peer-task 10640 --peer-task 10744 >/dev/null 2>&1
c=$?
if [ $c -eq 0 ]; then echo "new reply from sulphur naming 47c67a735ecb116d"; exit 0; fi
r=1; [ $c -ne 1 ] && r=$c
hit=$(T0=$T0 python3 -I "$HERE/scan-notes.py")
if [ -n "$hit" ]; then echo "note from sulphur: $hit"; exit 0; fi
hit=$(python3 -I "$HERE/rows-check.py" $READ)
if [ -n "$hit" ]; then echo "$hit"; exit 0; fi
show=$(timeout 30 ttp task sulphur show 10744 2>/dev/null)
st=$(echo "$show" | sed -n 2p | sed -n 's/.*status: \([a-z_]*\).*/\1/p')
case "$st" in done|failed|needs_review)
    case " $READ " in *" end "*) ;; *)
        echo "the serving project's task 10744 ended ($st): read its hand-off for the voice rows"; exit 0 ;;
    esac ;;
esac
if [ "$st" = waiting ] && ! echo "$show" | grep -q "runs/$RUN/"; then
    echo "the serving project's task 10744 no longer waits on run $RUN: find its new driver and rows"; exit 0
fi
if [ "$(date +%s)" -ge "$LATE" ]; then
    echo "past 20:30 PST 12-13 with no new voice rows from sulphur: its driver is past its last start (run $RUN); read its end state, no second ask"
    exit 0
fi
echo "no new voice rows from sulphur yet (its task 10744's driver, run $RUN)"
exit $r
