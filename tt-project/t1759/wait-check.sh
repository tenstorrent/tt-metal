#!/bin/bash
# Task 1759: exit 0 once the serving project (sulphur) has sent f201 rows on a tree with the audio-ref cuts:
# a reply naming our note 47c67a735ecb116d that is newer than the ones already read, a note to us newer than T0
# that speaks of f201 and carries such rows (a seconds figure or a rows path) or says its plan for them changed,
# any newer reply on one of our two notes, or a rows file in its f201 voice folder. Also 0 once LATE has passed
# (45 min after its own time for the rows). Read-only. 1 = not yet.
# Run in the project root. Notes taken in a wake are added to AFTER (ttp ack-wait) and T0 is moved (the scan).
AFTER="--after e4a5316811038be3 --after 642319252cb3a092 --after 0a2999830b360b92"
T0=1797166703.1   # the serving project's reply 0a2999830b360b92, 04:58:23 PST 12-13 (its warm fix, no rows)
LATE=1797182100   # 09:15 PST 12-13: its own time for the rows was about 08:30 PST
ROWS_DIR=/home/smarton/sulphur/ltx-server/tt-project/state/runs/32882/voice-f201   # its folder: listed only
ttp ack-wait probe --from sulphur --hash 47c67a735ecb116d $AFTER --peer-task 10640 >/dev/null 2>&1
c=$?
if [ $c -eq 0 ]; then echo "new reply from sulphur naming 47c67a735ecb116d"; exit 0; fi
r=1; [ $c -ne 1 ] && r=$c
hit=$(T0=$T0 python3 -I "$(dirname "$0")/scan-notes.py")
if [ -n "$hit" ]; then echo "note from sulphur: $hit"; exit 0; fi
for f in "$ROWS_DIR"/*.jsonl; do
    if [ -s "$f" ]; then echo "rows file in the serving project's f201 voice folder: $f"; exit 0; fi
done
if [ "$(date +%s)" -ge "$LATE" ]; then echo "past 09:15 PST 12-13 with no f201 rows from sulphur: ask it once"; exit 0; fi
echo "no f201 rows from sulphur on a tree with the cuts (its notes 642319252cb3a092 and 0a2999830b360b92: about 08:30 PST 12-13)"
exit $r
