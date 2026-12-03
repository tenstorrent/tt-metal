#!/bin/bash
# post1194.sh: the read of task 1194's CPU pair (and of the device twins, once their frames exist), called by
# chain1194.sh after the HyperFlow arm. One python process through fasth3-cpu, environment emptied, device mask kept.
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t1194
D=/home/smarton/fasth3/data/t1185; R=/home/smarton/fasth3/data/t1124
OUT=/home/smarton/fasth3/private/hyperflow-8fwd/cpu-1344
mkdir -p "$D/post-scratch" "$OUT" && cd "$D/post-scratch" || exit 2
exec "$T/clean1194.sh" "$ROOT/tt-project/harness/bin/fasth3-cpu" "$R/venv-ref/bin/python" -I "$T/post1194.py" \
  --out "$OUT" --hf "$D/cpu-hf" --lx "$D/cpu-lx" --picture "$D/inputs/ex4-first.png" --scratch "$D/post-scratch"
