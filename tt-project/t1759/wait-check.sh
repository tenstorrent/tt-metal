#!/bin/bash
# Task 1759: exit 0 once the serving project (sulphur) has sent f201 rows on a tree with the audio-ref cuts:
# a reply naming our note 47c67a735ecb116d that is newer than the ones already read, a note to us newer than T0
# that speaks of f201 and carries such rows (a seconds figure or a rows path) or says its plan for them changed,
# any newer reply on one of our three notes (8dd596079c9ba8c0 is the question of 09:20 PST 12-13 on when the
# rows run now), or rows in its f201 voice folder. Also 0 once LATE has passed. Read-only. 1 = not yet.
# Run in the project root. Notes taken in a wake are added to AFTER (ttp ack-wait) and T0 is moved (the scan).
AFTER="--after e4a5316811038be3 --after 642319252cb3a092 --after 0a2999830b360b92"
T0=1797181218.2   # the serving project's note cb662fe6cae2d597, 09:00:18 PST 12-13 (the newest one read; no rows)
LATE=1797190200   # 11:30 PST 12-13: f201's proof failed at 08:32 PST, its tree goes back about 10:10 PST
RUN=/home/smarton/sulphur/ltx-server/tt-project/state/runs/32882   # its folder: listed and read only
ROWS_DIR=$RUN/voice-f201
ttp ack-wait probe --from sulphur --hash 47c67a735ecb116d $AFTER --peer-task 10640 >/dev/null 2>&1
c=$?
if [ $c -eq 0 ]; then echo "new reply from sulphur naming 47c67a735ecb116d"; exit 0; fi
r=1; [ $c -ne 1 ] && r=$c
hit=$(T0=$T0 python3 -I "$(dirname "$0")/scan-notes.py")
if [ -n "$hit" ]; then echo "note from sulphur: $hit"; exit 0; fi
for f in "$ROWS_DIR"/*.jsonl "$ROWS_DIR"/manifest.json; do
    if [ -s "$f" ]; then echo "rows file in the serving project's f201 voice folder: $f"; exit 0; fi
done
# its driver writes 0 here once the voice rows are done (a failure text is not rows)
if [ "$(head -c 8 "$RUN/rows10640.rc" 2>/dev/null | tr -d '[:space:]')" = "0" ]; then
    echo "the serving project's driver marks f201's voice rows done: $RUN/rows10640.rc"; exit 0
fi
if [ "$(date +%s)" -ge "$LATE" ]; then
    echo "past 11:30 PST 12-13 with no f201 rows and no answer from sulphur: read its driver state, no second ask"
    exit 0
fi
echo "no f201 rows from sulphur on a tree with the cuts (its proof failed at 08:32 PST 12-13; asked for the new time in 8dd596079c9ba8c0)"
exit $r
