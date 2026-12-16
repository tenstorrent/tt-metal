#!/bin/bash
# Task 1952: first read (ECAPA whole clip and loud span, CPU only) of one label's clips, printed as a short table.
#   bash rows1952b.sh <label> [<label> ...]     e.g. rows1952b.sh b1-r b1-a
# Reads /home/smarton/fasth3/data/t1952/out/<label>/voice/{audio-*.npy,rows.jsonl}; writes out/first-<label>.jsonl.
set -u
Q=/home/smarton/fasth3/data/t1952
H=/home/smarton/fasth3/tt-metal/tt-project
for L in "$@"; do
  d=$Q/out/$L/voice
  ls $d/audio-*.npy > /dev/null 2>&1 || { echo "$L: no audio files in $d"; continue; }
  timeout 280 $H/harness/bin/fasth3-cpu /home/smarton/fasth3/data/ecapa/venv/bin/python -I "$(dirname "$0")/first1952.py" \
    $H/t1735 /home/smarton/fasth3/private/voice-ref/set /home/smarton/fasth3/data/ecapa/dl-ecapa $Q/ecapa-work \
    $Q/out/first-$L.jsonl $d > $Q/out/first-$L.log 2>&1 || { echo "$L: first read failed"; tail -3 $Q/out/first-$L.log | cut -c1-200; continue; }
  python3 -I - $Q/out/first-$L.jsonl $d/rows.jsonl $L <<'PY'
import json, sys
from collections import defaultdict

rows = [json.loads(x) for x in open(sys.argv[1])]
wall, load = {}, None
for x in open(sys.argv[2]):
    r = json.loads(x)
    if r.get("kind") == "clip":
        wall[f"{r.get('arm')}-s{r.get('seed')}"] = r.get("wall_s")
    if r.get("kind") == "load":
        load = r.get("load_s")
by = defaultdict(list)
for r in rows:
    by[r["name"].rsplit("-s", 1)[0]].append(r)
j = lambda v: " / ".join("none" if x is None else f"{x:.3f}" for x in v)
print(f"{sys.argv[3]} (load {load} s)")
for arm, rs in by.items():
    rs.sort(key=lambda r: r["name"])
    print(
        f"  {arm} [{','.join(r['name'].rsplit('-s', 1)[1] for r in rs)}]: sB {j([r['sB_whole'] for r in rs])} | sA {j([r['sA_whole'] for r in rs])}"
        f" | span sB {j([r['sB_span'] for r in rs])} | dBFS {min(r['rms_dbfs'] for r in rs)}..{max(r['rms_dbfs'] for r in rs)}"
        f" | clip share max {max(r['clip_share'] for r in rs)} | peak max {max(r['peak'] for r in rs)}"
        f" | s a clip {' / '.join(str(wall.get(r['name'])) for r in rs)}"
    )
PY
done
