#!/bin/bash
# confirm1487.sh [crop windows of the motion clip, L=x,y,w,h ...]: the read of the three fresh clips of the confirm
# job (RULE.txt, addenda of 12-08). CPU only: run it through harness/bin/fasth3-cpu. Per clip: the as served, prc and
# picture-referenced frames from the job's lossless frames (confirm1487.py frames), their raw exports and rows
# (task 1482's rule1449.py post), then the played pair, the sheets and the lines (confirm1487.py read).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
R1449=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1482/tt-project/t1482/rule1449.py
F=/home/smarton/fasth3; SRC=$F/data/t1487; OUT=$SRC/out/v1th; X=$F/private/erosmax-colour/t1487/confirm
fresh_clip() {  # <scene> <name> <class> <start picture> [crop windows]
  local sc=$1 n=$2 cls=$3 pic=$4 x=$X/$1; shift 4
  mkdir -p $x/ramp $SRC/confirm
  if [ ! -e $x/ramp/$n.done ]; then
    $PY -I $D/confirm1487.py frames $n $OUT/$n.yuv $OUT/$n.json $pic $SRC/confirm $x/ramp/$n.json
    local ids="$n.a0" t
    for t in prb pic; do [ -e $SRC/confirm/$n.$t.yuv ] && ids="$ids $n.$t"; done
    T1449_X=$x T1449_PIC=$pic $PY -I $R1449 post $SRC/confirm $ids
    rm -f $SRC/confirm/$n.a0.yuv $SRC/confirm/$n.prb.yuv $SRC/confirm/$n.pic.yuv
    touch $x/ramp/$n.done
  fi
  $PY -I $D/confirm1487.py read $x $n $cls $pic $x/read-$n.json "$@" | tee $x/read-$n.txt
}
fresh_clip fa v1th-fas-10-f8-2p-s44 face $SRC/frames/fa-first.png
fresh_clip ex4s45 v1th-ex4s-10-f8-2p-s45 still $SRC/frames/ex4-first.png
fresh_clip mo v1th-mos-10-f8-2p-s44 motion $SRC/frames/mo-first.png "$@"
echo "CONFIRM1487 read done"
