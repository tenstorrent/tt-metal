#!/bin/bash
# Task 1759: exit 0 once the serving project (sulphur) has answered our note 47c67a735ecb116d, or has sent
# a note newer than it that speaks of f201 on a tree with the audio-ref cuts. Read-only. 1 = not yet.
# Run in the project root. Notes taken in a wake are added to AFTER (ttp ack-wait) and T0 is moved (the scan).
AFTER="--after e4a5316811038be3"
T0=1797165118.7   # our reply 47c67a735ecb116d, 04:31:58 PST 12-13
ttp ack-wait probe --from sulphur --hash 47c67a735ecb116d $AFTER --peer-task 10640 >/dev/null 2>&1
c=$?
if [ $c -eq 0 ]; then echo "reply from sulphur naming 47c67a735ecb116d"; exit 0; fi
r=1; [ $c -ne 1 ] && r=$c
hit=$(T0=$T0 python3 -I - <<'PY'
import json, os, re
t0 = float(os.environ["T0"])
words = re.compile(r"keep_audio_encoder|first audio|first request|voice-f201|newer tree|new tree|b81e9c0ca|3dba04a27|a23a4f666|662374041")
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
        print(d.get("fp"))
        break
PY
)
if [ -n "$hit" ]; then echo "note $hit from sulphur on f201 and a tree with the cuts"; exit 0; fi
echo "no answer from sulphur on 47c67a735ecb116d and no f201 rows on a tree with the cuts"
exit $r
