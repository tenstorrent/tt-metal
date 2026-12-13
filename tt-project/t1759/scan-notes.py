# Task 1759, read-only helper of wait-check.sh: prints one line for the first note from sulphur to FastH3 newer
# than T0 (seconds, from the caller) that is a reply on one of our three notes, or that speaks of the voice rows'
# box or task (f201, f302, its task 10744) and either carries rows (a seconds figure with a decimal, or a rows
# path) or says its plan for the rows changed.
import json
import os
import re

t0 = float(os.environ["T0"])
words = re.compile(r"keep_audio_encoder|first audio|first voice|first request|voice-f201|voice rows?|five-job|LightX2V")
rows = re.compile(r"\d+\.\d+\s*s\b|rows\.jsonl?|rows\.md|/voice-f201|/runs/\d+/")
box = re.compile(r"f201|f302|om-f3-gbh02|10744")
changed = re.compile(r"will not|won't|cannot|can not|no rows|slip|later than|instead", re.I)
OURS = ("ccb6e5d42339b0ea", "47c67a735ecb116d", "8dd596079c9ba8c0")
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
    if d.get("reply_to") in OURS or any(o in s for o in OURS):
        print(d.get("fp"), "a reply on our note")
        break
    if box.search(s) and words.search(s) and rows.search(s):
        print(d.get("fp"), "on the voice rows, with rows")
        break
    if box.search(s) and words.search(s) and changed.search(s):
        print(d.get("fp"), "on the voice rows: a change of its plan")
        break
