#!/bin/bash
# levera.sh: lever A (constant pixel trim) of the colour rule, RULE.txt. CPU only: run it through
# harness/bin/fasth3-cpu. Reads 1449's as-served raw exports, writes the base (a0) and the two forms (ps, pg) under
# /home/smarton/fasth3/data/t1482/trim, posts their rows to /home/smarton/fasth3/private/erosmax-colour/t1482 and
# removes the frames again.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
SRC=/home/smarton/fasth3/data/t1482/trim; X=/home/smarton/fasth3/private/erosmax-colour/t1482
P9=/home/smarton/fasth3/private/erosmax-colour/t1449; O9=/home/smarton/fasth3/data/t1449/out/v1th
F9=/home/smarton/fasth3/data/t1449/frames
mkdir -p $SRC $X
trim_clip() {  # <folder of the as-served export> <name> <start picture>
  [ -e $X/rows/$2-pg.json ] && return 0
  $PY -I $D/trim1482.py $1/$2.mp4 $O9/$2.json $SRC $2
  T1449_X=$X T1449_PIC=$3 $PY -I $D/rule1449.py post $SRC $2.a0 $2.ps $2.pg
  rm -f $SRC/$2.a0.yuv $SRC/$2.ps.yuv $SRC/$2.pg.yuv
}
for s in 44 42 43; do trim_clip $P9/clips v1th-ex4s-10-f8-2p-s$s $F9/ex4-first.png; done
trim_clip $P9/motion/clips v1th-ex2s-10-f8-2p-s44 $F9/ex2-first.png
echo "LEVERA DONE"
