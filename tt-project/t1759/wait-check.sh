#!/bin/bash
# Task 1759: exit 0 once the serving project (sulphur) has f201 rows on a tree with the audio-ref cuts:
# a reply naming our note 47c67a735ecb116d that is newer than the ones already read, a note to us newer than T0
# that speaks of f201 and carries such rows (a seconds figure or a rows path) or says its plan for them changed,
# any newer reply on one of our three notes, clip rows of its LightX2V voice-row driver (its task 10744,
# rows-check.py), rows in its older f201 voice folder, or its task 10744 ended. Also 0 once LATE has passed.
# Read-only. 1 = not yet. Run in the project root. Notes taken in a wake are added to AFTER (ttp ack-wait)
# and T0 is moved (the scan).
AFTER="--after e4a5316811038be3 --after 642319252cb3a092 --after 0a2999830b360b92"
T0=1797182736.5   # the serving project's note 5f8a9da1acbe1cd8, 09:25 PST 12-13 (the newest one read; no rows)
LATE=1797193800   # 12:30 PST 12-13: its note gives rows about 11:40 PST if the user's stream ends at 10:00 PST
RUN=/home/smarton/sulphur/ltx-server/tt-project/state/runs/32882   # its folder: listed and read only
ROWS_DIR=$RUN/voice-f201
HERE=$(dirname "$0")
ttp ack-wait probe --from sulphur --hash 47c67a735ecb116d $AFTER --peer-task 10640 --peer-task 10744 >/dev/null 2>&1
c=$?
if [ $c -eq 0 ]; then echo "new reply from sulphur naming 47c67a735ecb116d"; exit 0; fi
r=1; [ $c -ne 1 ] && r=$c
hit=$(T0=$T0 python3 -I "$HERE/scan-notes.py")
if [ -n "$hit" ]; then echo "note from sulphur: $hit"; exit 0; fi
hit=$(python3 -I "$HERE/rows-check.py")
if [ -n "$hit" ]; then echo "$hit"; exit 0; fi
for f in "$ROWS_DIR"/*.jsonl "$ROWS_DIR"/manifest.json; do
    if [ -s "$f" ]; then echo "rows file in the serving project's f201 voice folder: $f"; exit 0; fi
done
# its older driver writes 0 here once the voice rows are done (a failure text is not rows)
if [ "$(head -c 8 "$RUN/rows10640.rc" 2>/dev/null | tr -d '[:space:]')" = "0" ]; then
    echo "the serving project's driver marks f201's voice rows done: $RUN/rows10640.rc"; exit 0
fi
# its task 10744 hands the rows off (manifest path, release, first request after a load beside warm)
st=$(timeout 30 ttp task sulphur show 10744 2>/dev/null | sed -n 2p | sed -n 's/.*status: \([a-z_]*\).*/\1/p')
case "$st" in done|failed|needs_review)
    echo "the serving project's task 10744 ended ($st): read its hand-off for the f201 voice rows"; exit 0 ;;
esac
if [ "$(date +%s)" -ge "$LATE" ]; then
    echo "past 12:30 PST 12-13 with no f201 voice rows from sulphur: read its driver state, no second ask"
    exit 0
fi
echo "no f201 voice rows from sulphur yet (f201 serves b81e9c0ca24f; its rows wait for an hour without a user's stream clip, note 5f8a9da1acbe1cd8)"
exit $r
