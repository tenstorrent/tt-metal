#!/bin/bash
# Task 1441, Euler recheck of task 1418's locked-text cells (control2/RULE-ADDENDUM-EULER-RECHECK.txt): stage
# cases-lk.json with task 1418's cases ex4lk, ex4lks and ex4lkn unchanged (read from its cases.json, which is not
# touched). run1441.sh reads this file when a plan names an ex4lk* token. Nothing outside
# /home/smarton/fasth3/data/t1441 is written.
set -eu
S=/home/smarton/fasth3/data/t1418; R=/home/smarton/fasth3/data/t1441
for f in ex4-first.png ex4-last.png; do [ -s $S/frames/$f ] || { echo "T1441_INPUT missing picture $f"; exit 2; }; done
python3 - $S/cases.json $R/cases-lk.json <<'PY'
import hashlib, json, os, sys
src, dst = sys.argv[1:3]
c = json.load(open(src))
WANT = {"ex4lk": ("7162a78b1723", 1305), "ex4lks": ("7162a78b1723", 1305), "ex4lkn": ("b01311727757", 1205)}
out = {}
for k, (h, n) in WANT.items():
    e = c[k]
    t = e["video_prompt"]
    assert hashlib.sha256(t.encode()).hexdigest() == e["sha256"] and e["sha256"].startswith(h) and len(t) == n == e["chars"], k
    out[k] = e
if os.path.exists(dst):
    assert json.load(open(dst)) == out, "cases-lk.json exists and differs: never rewritten"
else:
    json.dump(out, open(dst + ".tmp", "w"), indent=1, sort_keys=True)
    os.replace(dst + ".tmp", dst)
for k, e in out.items():
    print("T1441 case", k, e["chars"], "chars sha256", e["sha256"][:12])
PY
