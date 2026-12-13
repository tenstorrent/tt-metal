#!/bin/bash
# Task 1759: exit 0 once the serving project (sulphur) has sent f201 rows on a tree with the audio-ref cuts:
# a reply naming our note 47c67a735ecb116d that is newer than the ones already read, a note to us newer than T0
# that speaks of f201 and such rows, or a rows file in its f201 voice folder. Read-only. 1 = not yet.
# Run in the project root. Notes taken in a wake are added to AFTER (ttp ack-wait) and T0 is moved (the scan).
# Also 0 when sulphur answers our note ccb6e5d42339b0ea (the padded lengths to warm, 04:45 PST 12-13) with an ask.
AFTER="--after e4a5316811038be3 --after 642319252cb3a092"
T0=1797165670.1   # the serving project's reply 642319252cb3a092, 04:41:10 PST 12-13 (a plan, no rows)
ROWS_DIR=/home/smarton/sulphur/ltx-server/tt-project/state/runs/32882/voice-f201   # its folder: listed only
ttp ack-wait probe --from sulphur --hash 47c67a735ecb116d $AFTER --peer-task 10640 >/dev/null 2>&1
c=$?
if [ $c -eq 0 ]; then echo "new reply from sulphur naming 47c67a735ecb116d"; exit 0; fi
r=1; [ $c -ne 1 ] && r=$c
hit=$(T0=$T0 python3 -I - <<'PY'
import json, os, re
t0 = float(os.environ["T0"])
words = re.compile(r"keep_audio_encoder|first audio|first request|voice-f201|voice rows?|five-job|LightX2V|newer tree|new tree|b81e9c0ca|3dba04a27|a23a4f666|662374041")
OURS = "ccb6e5d42339b0ea"
asks = re.compile(r"need|send|please|\?|helper|code|portrait|square|shape", re.I)
try:
    f = open("/home/smarton/.tt-project/upstream.jsonl")
except OSError:
    raise SystemExit(0)
for line in f:
    try:
        d = json.loads(line)
        ts = float(d.get("ts", 0))
    except Exception:
        continue
    if ts <= t0 or d.get("project") != "sulphur" or d.get("to") != "FastH3":
        continue
    s = str(d.get("spec", ""))
    if "f201" in s and words.search(s):
        print(d.get("fp"), "on f201 and a tree with the cuts")
        break
    if (d.get("reply_to") == OURS or OURS in s) and asks.search(s):
        print(d.get("fp"), "asking on our note", OURS)
        break
PY
)
if [ -n "$hit" ]; then echo "note from sulphur: $hit"; exit 0; fi
for f in "$ROWS_DIR"/*.jsonl; do
    if [ -s "$f" ]; then echo "rows file in the serving project's f201 voice folder: $f"; exit 0; fi
done
echo "no f201 rows from sulphur on a tree with the cuts (its note 642319252cb3a092: about 08:30 PST 12-13)"
exit $r
