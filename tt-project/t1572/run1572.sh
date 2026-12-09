#!/bin/bash
# t1572: the nine pairs of the spec's step 4 through recompute1572.py, one process at a time through fasth3-cpu
# (nice 19). A pair whose JSON exists is skipped, so a rerun resumes. CPU only.
set -u
ROOT=/home/smarton/fasth3/tt-metal
HERE=$ROOT/tt-project/worktrees/t1572/tt-project/t1572
PY=$ROOT/python_env/bin/python
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
OUT=${OUT:-/home/smarton/fasth3/private/erosmax-colour/t1572}
D20=/home/smarton/fasth3/data/t1520
D82=/home/smarton/fasth3/data/t1482
mkdir -p "$OUT/rows"
replay_pair() { # name w h picture off
  [ -s "$OUT/rows/$1.json" ] && return 0
  "$CPU" "$PY" "$HERE/recompute1572.py" "$1" "$2" "$3" "$4" "$5" "$OUT" || echo "FAILED $1 rc=$?"
}
for seed in 44 42 43; do
  replay_pair "ex4s-10-1344x768-s$seed" 1344 768 "$D20/frames/ex4-first-1344x768.png" "$D82/out/v1th/v1th-ex4s-10-f8-2r-s$seed.yuv"
done
echo "TEN DONE $(ls "$OUT/rows" | grep -c 'ex4s-10-.*json$') of 3"
for seed in 44 42 43; do
  replay_pair "ex4s-15-1344x768-s$seed" 1344 768 "$D20/frames/ex4-first-1344x768.png" "$D20/out/v1t/v1t-ex4s-15-1344x768-f8-2o-s$seed.yuv"
  replay_pair "ex4s-8-768x768-s$seed" 768 768 "$D20/frames/ex4-first-768x768.png" "$D20/out/v1t/v1t-ex4s-8-768x768-f8-2o-s$seed.yuv"
done
echo "ALL DONE $(ls "$OUT/rows" | grep -c json$) of 9"
