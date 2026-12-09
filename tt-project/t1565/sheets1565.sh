#!/bin/bash
# t1565: crops sheets (off, off+exp, old+exp, new+exp at frames 8, 24, 120, last) for four more pairs, after the
# coordinator's update of 21:43 EST 12-08. CPU only, one process at a time through fasth3-cpu; resumable.
set -u
ROOT=/home/smarton/fasth3/tt-metal
HERE=$ROOT/tt-project/t1565
PY=$ROOT/python_env/bin/python
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
OUT=/home/smarton/fasth3/private/erosmax-colour/t1565
D20=/home/smarton/fasth3/data/t1520
D82=/home/smarton/fasth3/data/t1482
mkdir -p "$OUT/rows-sheets"
one() { # name w h picture off
  [ -s "$OUT/fourway-$1.png" ] && return 0
  "$CPU" "$PY" "$HERE/recompute1565.py" "$1" "$2" "$3" "$4" "$5" - "$OUT/rows-sheets/$1.json" "$OUT/fourway-$1.png" || echo "FAILED $1 rc=$?"
}
for seed in 42 43; do
  one "ex4s-10-1344x768-s$seed" 1344 768 "$D20/frames/ex4-first-1344x768.png" "$D82/out/v1th/v1th-ex4s-10-f8-2r-s$seed.yuv"
done
one ex4s-8-768x768-s44 768 768 "$D20/frames/ex4-first-768x768.png" "$D20/out/v1t/v1t-ex4s-8-768x768-f8-2o-s44.yuv"
one ex4s-15-1344x768-s43 1344 768 "$D20/frames/ex4-first-1344x768.png" "$D20/out/v1t/v1t-ex4s-15-1344x768-f8-2o-s43.yuv"
echo "SHEETS DONE $(ls "$OUT" | grep -c '^fourway-.*png$')"
