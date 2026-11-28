#!/bin/bash
# t926: the tables of the 10 s clip A/B (clip926.sh's results). Read-only.
# Usage: clip926_table.sh [results.jsonl]   (default /home/smarton/fasth3/data/t926/clip/results.jsonl)
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t926
F=${1:-/home/smarton/fasth3/data/t926/clip/results.jsonl}
[ -r "$F" ] || { echo "no results: $F"; exit 1; }
python3 $D/fasth3_ab.py table "$F"
echo "--- reconcile: serial -> group, forwards and set-up"
python3 $D/fasth3_ab.py table "$F" --reconcile serial group forwards,set-up | $P/harness/bin/fasth3-reconcile
echo "--- same output? md5 of the video per seed, by arm"
python3 - "$F" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
by = {}
for r in rows:
    if r.get("kind") == "timed":
        by.setdefault(r["seed"], {}).setdefault(r["arm"], set()).add((r.get("md5_video"), r.get("md5_audio")))
bad = [s for s, a in sorted(by.items()) if len(a) > 1 and len({tuple(sorted(v)) for v in a.values()}) > 1]
print(f"seeds with both arms: {sum(1 for a in by.values() if len(a) > 1)}; seeds whose video/audio md5 differ between arms: {bad or 'none'}")
PY
