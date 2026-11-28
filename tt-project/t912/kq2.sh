#!/bin/bash
# kq2.sh <run>: rerun kq912.py on a fetched run's two profiled arms (safe to rerun).
D=/home/smarton/fasth3/data/exabox/${1:?usage: kq2.sh <run>}
cd /home/smarton/fasth3/tt-metal || exit 2
for o in out_rtprofb out_mprofb; do
  tt-project/harness/bin/fasth3-cpu python3 tt-project/t912/kq912.py "$D/$o" > "$D/$o/kq.txt.tmp" && mv "$D/$o/kq.txt.tmp" "$D/$o/kq.txt" || exit 1
  echo "[kq2] $o done"
done
