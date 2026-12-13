#!/bin/bash
# Task 1759: exit 0 once the serving project (sulphur) has voice rows on a tree with the audio-ref cuts to read:
# a reply naming our note 47c67a735ecb116d that is newer than the ones already read, a note to us newer than T0
# that speaks of the voice rows (f201, f302, its task 10744) and carries rows (a seconds figure or a rows path)
# or says its plan for them changed, any newer reply on one of our three notes, rows of its voice-row driver
# (its task 10744, run 33253, test renders on f302 from a private build of ltx-rt b81e9c0ca24f: rows-check.py),
# or its task 10744 ended. Also 0 once LATE has passed.
# Read-only. 1 = not yet. Run in the project root. Notes taken in a wake are added to AFTER (ttp ack-wait),
# T0 is moved (the scan) and a voice leg read in a wake is added to READ (rows-check.py).
AFTER="--after e4a5316811038be3 --after 642319252cb3a092 --after 0a2999830b360b92"
T0=1797191421.2   # the serving project's note 02f143447c069f64, 11:50 PST 12-13 (the newest one read; not on these rows)
LATE=1797203700   # 15:15 PST 12-13: its driver starts no leg after 14:35 PST and its own time for the rows is 15:00 PST
READ=""           # voice legs already read: LV (LightX2V), EV (ErosMax)
HERE=$(dirname "$0")
ttp ack-wait probe --from sulphur --hash 47c67a735ecb116d $AFTER --peer-task 10640 --peer-task 10744 >/dev/null 2>&1
c=$?
if [ $c -eq 0 ]; then echo "new reply from sulphur naming 47c67a735ecb116d"; exit 0; fi
r=1; [ $c -ne 1 ] && r=$c
hit=$(T0=$T0 python3 -I "$HERE/scan-notes.py")
if [ -n "$hit" ]; then echo "note from sulphur: $hit"; exit 0; fi
hit=$(python3 -I "$HERE/rows-check.py" $READ)
if [ -n "$hit" ]; then echo "$hit"; exit 0; fi
# its task 10744 hands the rows off (table path, tree, cache labels, overhead of voice against plain)
st=$(timeout 30 ttp task sulphur show 10744 2>/dev/null | sed -n 2p | sed -n 's/.*status: \([a-z_]*\).*/\1/p')
case "$st" in done|failed|needs_review)
    echo "the serving project's task 10744 ended ($st): read its hand-off for the voice rows"; exit 0 ;;
esac
if [ "$(date +%s)" -ge "$LATE" ]; then
    echo "past 15:15 PST 12-13 with no voice rows from sulphur: read its driver state (run 33253), no second ask"
    exit 0
fi
echo "no voice rows from sulphur yet (its task 10744 renders them on f302 from a private b81e9c0ca24f build, legs after 12:45 PST, its time for the rows 15:00 PST; f201 serves users)"
exit $r
