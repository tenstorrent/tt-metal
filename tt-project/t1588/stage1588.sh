#!/bin/bash
# t1588, blx04 side: the small stage for yyz2-d30u08 (tree of the tip, driver, cases, frames, lists) and its send.
# Usage: stage1588.sh small|build   (CPU and disk only: no device, no lock)
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; G=/home/smarton/fasth3/tt-metal
S=/home/smarton/fasth3/data/t1588/stage; SHA=ba296b215de653fbed0076d0a75e3e1915e176db
B0=/home/smarton/fasth3/data/builds/f1d42f712847
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
case ${1:?small or build} in
small)
  mkdir -p $S/in/frames $S/bin
  W=$S/tree-${SHA:0:12}
  if [ ! -e $W/COMMIT ]; then
    rm -rf $W.new; mkdir -p $W.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
    echo $SHA > $W.new/COMMIT; mv $W.new $W
  fi
  git -C $B0 diff --quiet $SHA -- ttnn tt_metal   # the build's sources are the tip's
  cp $P/t1526/drive_flash1526.py $S/in/drive_flash.py
  cp $P/t1526/cases1526.json $S/in/cases.json
  cp /home/smarton/fasth3/data/t1444/frames/ex4-first.png /home/smarton/fasth3/data/t1444/frames/ex4-last.png $S/in/frames/
  cp $P/t1452/req1452.txt $S/in/req.txt
  cp $P/t1452/imp1452.py $S/bin/imp.py
  cp $P/t1588/box1588.sh $P/t1588/job1588.sh $S/bin/
  cp /home/smarton/fasth3/data/flash/SHA256SUMS.fl2va_bf16 $S/in/SHA256SUMS.flash
  cp /home/smarton/models/minimax-h3/SHA256SUMS $S/in/SHA256SUMS.minimax-h3
  printf '%s  %s\n' 97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
    9297f4505bfdef59c3014d11274411809c19b0abfe26161cab2b425a696df447 minimax_h3_hyperflow_8step_v1.0.safetensors > $S/in/SHA256SUMS.adapters
  (cd $S && find in bin -type f | sort | xargs sha256sum > $S/SHA256SUMS.small)
  "${RS[@]}" $S/in $S/bin $S/tree-${SHA:0:12} $S/SHA256SUMS.small $BOX:$T/
  $SSH $BOX "cd $T && sha256sum -c --quiet SHA256SUMS.small && cat tree-${SHA:0:12}/COMMIT && touch DONE-small"
  ;;
build)
  "${RS[@]}" --exclude=/.git --exclude=/.cpmcache --exclude=/tech_reports --exclude=/docs --exclude=/tt-train \
    --exclude=/models --exclude=/tests --exclude=/tt-project --exclude=/build_Release/_deps \
    --exclude=/build_Release/CMakeFiles --exclude='__pycache__' \
    $B0/ $BOX:$T/build-f1d42f712847/
  $SSH $BOX "cd $T/build-f1d42f712847 && ls ttnn/ttnn/_ttnn.so build_Release/lib | head -3 && du -sh . | cut -f1 && touch $T/DONE-build"
  ;;
*) echo "small or build"; exit 2 ;;
esac
