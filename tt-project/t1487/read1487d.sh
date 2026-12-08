#!/bin/bash
# read1487d.sh: the read of the device on/off chain (RULE.txt P3, P4). CPU only: run it through harness/bin/fasth3-cpu.
# Lines of read1487d.py (bytes, frame 1, seconds), then task 1449's rule rows on the raw exports, key off = as served.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
F=/home/smarton/fasth3; SRC=$F/data/t1487; X=$F/private/erosmax-colour/t1487/device
mkdir -p $X
{
  $PY -I $D/read1487d.py $SRC
  OFF=v1tl-ex4s-10-f8-2o-s44; ON=v1tl-ex4s-10-f8-2p-s44
  if [ -e $SRC/out/v1tl/$OFF.yuv ] && [ -e $SRC/out/v1tl/$ON.yuv ]; then
    export T1449_X=$X T1449_PIC=$SRC/frames/ex4-first.png
    $PY -I $D/rule1449.py post $SRC/out/v1tl $OFF $ON > $X/post.log 2>&1 || echo "rule1449 post failed: $X/post.log"
    $PY -I $D/rule1449.py table $OFF=$ON
    $PY -I $D/rule1449.py motion $OFF=$ON
  fi
  echo "READ1487D done"
} 2>&1 | tee $X/read.txt
