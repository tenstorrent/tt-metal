#!/bin/bash
# At the given epoch (16:24 PST), if the blx04 chain has not ended, writes the device rows it has so far
# (judge1716.py on the labels that exist) and posts them as a partial ROWS note. The chain posts the full one itself.
set -u
Q=/home/smarton/fasth3/data/t1716; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
AT=${1:?epoch}
n=$((AT - $(date +%s))); [ $n -gt 0 ] && sleep $n
[ -e $Q/blx04/CHAIN-END ] && { echo "chain ended: nothing to do"; exit 0; }
rows() { grep -c '"frames_sha256": "' "$Q/out/$1/results.jsonl" 2>/dev/null || true; }
b=w1-before; for l in w2-before p1-before; do [ "$(rows $l)" -gt "$(rows $b)" ] 2>/dev/null && b=$l; done
a=p1-after; [ "$(rows s1-after)" -gt "$(rows p1-after)" ] 2>/dev/null && a=s1-after
line=$($PY $Q/job/judge1716.py $b $a blx04 2>&1 | tail -1)
ttp note "ROWS /home/smarton/fasth3/data/t1716/DEVICE-ROWS-1716.tsv (partial at $(TZ=America/Los_Angeles date '+%H:%M PST'), the blx04 chain still runs; rows so far: before $(rows $b), after $(rows $a)): $line" || true
