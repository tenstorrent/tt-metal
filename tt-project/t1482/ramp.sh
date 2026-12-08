#!/bin/bash
# ramp.sh: the pixel-ramp cell of the colour rule, RULE.txt. CPU only: run it through
# harness/bin/fasth3-cpu. Reads 1449's as-served raw exports, writes forms pr and pf under
# /home/smarton/fasth3/data/t1482/trim, posts their rows beside lever A's a0 rows and removes the frames again.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
SRC=/home/smarton/fasth3/data/t1482/trim; X=/home/smarton/fasth3/private/erosmax-colour/t1482
P9=/home/smarton/fasth3/private/erosmax-colour/t1449; O9=/home/smarton/fasth3/data/t1449/out/v1th
F9=/home/smarton/fasth3/data/t1449/frames; C=$X/ramp
mkdir -p $SRC $C
H=v1th-ex4s-10-f8-2p-s; PAN=v1th-ex2s-10-f8-2p-s44
for s in 44 42 43; do $PY -I $D/ramp1482.py stat $P9/clips/$H$s.mp4 $O9/$H$s.json $C/$H$s.json; done
$PY -I $D/ramp1482.py stat $P9/motion/clips/$PAN.mp4 $O9/$PAN.json $C/$PAN.json
ramp_clip() {  # <folder of the as-served export> <name> <start picture> <curves of form pf...>
  local dir=$1 n=$2 pic=$3; shift 3
  [ -e $X/rows/$n-pf.json ] && return 0
  $PY -I $D/ramp1482.py apply $dir/$n.mp4 $O9/$n.json $SRC $n pr $C/$n.json
  $PY -I $D/ramp1482.py apply $dir/$n.mp4 $O9/$n.json $SRC $n pf "$@"
  cp $SRC/$n.pr.ramp.json $SRC/$n.pf.ramp.json $C/
  T1449_X=$X T1449_PIC=$pic $PY -I $D/rule1449.py post $SRC $n.pr $n.pf
  rm -f $SRC/$n.pr.yuv $SRC/$n.pf.yuv
}
ramp_clip $P9/clips ${H}44 $F9/ex4-first.png $C/${H}42.json $C/${H}43.json
ramp_clip $P9/clips ${H}42 $F9/ex4-first.png $C/${H}44.json $C/${H}43.json
ramp_clip $P9/clips ${H}43 $F9/ex4-first.png $C/${H}44.json $C/${H}42.json
ramp_clip $P9/motion/clips $PAN $F9/ex2-first.png $C/${H}44.json $C/${H}42.json $C/${H}43.json
echo "RAMP DONE"
