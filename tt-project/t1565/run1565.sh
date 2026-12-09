#!/bin/bash
# t1565: every FastH3 ErosMax pair through recompute1565.py, one process at a time through fasth3-cpu.
# A pair whose JSON exists is skipped, so a rerun resumes. CPU only.
set -u
ROOT=/home/smarton/fasth3/tt-metal
HERE=$ROOT/tt-project/t1565
PY=$ROOT/python_env/bin/python
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
OUT=/home/smarton/fasth3/private/erosmax-colour/t1565/rows
D20=/home/smarton/fasth3/data/t1520
D82=/home/smarton/fasth3/data/t1482
mkdir -p "$OUT"
one() { # name w h picture off on
  [ -s "$OUT/$1.json" ] && return 0
  "$CPU" "$PY" "$HERE/recompute1565.py" "$1" "$2" "$3" "$4" "$5" "$6" "$OUT/$1.json" || echo "FAILED $1 rc=$?"
}
wide() { # seconds seed
  if [ "$1" = 10 ]; then
    one "ex4s-10-1344x768-s$2" 1344 768 "$D20/frames/ex4-first-1344x768.png" "$D82/out/v1th/v1th-ex4s-10-f8-2r-s$2.yuv" -
  else
    one "ex4s-$1-1344x768-s$2" 1344 768 "$D20/frames/ex4-first-1344x768.png" \
      "$D20/out/v1t/v1t-ex4s-$1-1344x768-f8-2o-s$2.yuv" "$D20/out/v1t/v1t-ex4s-$1-1344x768-f8-2p-s$2.yuv"
  fi
}
square() {
  one "ex4s-$1-768x768-s$2" 768 768 "$D20/frames/ex4-first-768x768.png" \
    "$D20/out/v1t/v1t-ex4s-$1-768x768-f8-2o-s$2.yuv" "$D20/out/v1t/v1t-ex4s-$1-768x768-f8-2p-s$2.yuv"
}
wide 10 44
for seed in 42 43; do wide 10 $seed; done
for seed in 44 42 43; do
  for sec in 4 5 6 8; do wide $sec $seed; done
  for sec in 4 8 10; do square $sec $seed; done
done
for seed in 44 42 43; do wide 15 $seed; square 15 $seed; done
echo "ALL DONE $(ls "$OUT" | grep -c json$) of 30"
