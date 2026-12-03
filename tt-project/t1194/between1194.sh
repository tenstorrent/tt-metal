#!/bin/bash
# between1194.sh: LightX2V's CPU clip read alone against the start picture, the moment it exists: chain1194.sh runs
# it between the two arms (fasth3-cpu runs one process of a task at a time), with a 900 s limit. It writes
# lx-alone.txt, numbers-lx-alone.json, the crops lx-alone.<window>.f<NNN>.png and the clip with its frame-difference
# video under /home/smarton/fasth3/private/hyperflow-8fwd/cpu-1344. CPU only, through fasth3-cpu, the reference
# venv's python with -I from a scratch folder; if the LightX2V device twin's clip exists it is read beside.
set -u
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t1194
D=/home/smarton/fasth3/data/t1185; R=/home/smarton/fasth3/data/t1124
OUT=/home/smarton/fasth3/private/hyperflow-8fwd/cpu-1344
mkdir -p "$D/post-scratch" "$OUT" && cd "$D/post-scratch" || exit 2
exec "$T/clean1194.sh" "$ROOT/tt-project/harness/bin/fasth3-cpu" "$R/venv-ref/bin/python" -I "$T/post1194.py" \
  --only lx --out "$OUT" --lx "$D/cpu-lx" --picture "$D/inputs/ex4-first.png" --scratch "$D/post-scratch"
