#!/bin/bash
# t1588, blx04 side: the small stage for yyz2-d30u08 (tree of the tip, driver, cases, frames, lists) and its send.
# Usage: stage1588.sh small|build [<build key>]|tree <commit> [<build key>]|weights|more   (CPU and disk only: no device, no lock)
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; G=/home/smarton/fasth3/tt-metal
S=/home/smarton/fasth3/data/t1588/stage; SHA=ba296b215de653fbed0076d0a75e3e1915e176db
B0=/home/smarton/fasth3/data/builds/f1d42f712847
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; H3=/home/smarton/models/minimax-h3
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
case ${1:?small, build, weights or more} in
small)
  mkdir -p $S/in/frames $S/bin
  W=$S/tree-${SHA:0:12}
  if [ ! -e $W/COMMIT ]; then
    rm -rf $W.new; mkdir -p $W.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
    echo $SHA > $W.new/COMMIT; mv $W.new $W
  fi
  git -C $B0 diff --quiet $SHA -- ttnn tt_metal   # the build's sources are the tip's
  cp $P/t1588/drive_flash1588.py $S/in/drive_flash.py
  mkdir -p $S/tasks; echo T1588_BUILD=1 > $S/tasks/build.env
  cp $P/t1526/cases1526.json $S/in/cases.json
  cp /home/smarton/fasth3/data/t1444/frames/ex4-first.png /home/smarton/fasth3/data/t1444/frames/ex4-last.png $S/in/frames/
  cp $P/t1452/req1452.txt $S/in/req.txt
  cp $P/t1452/imp1452.py $S/bin/imp.py
  cp $P/t1588/box1588.sh $P/t1588/job1588.sh $S/bin/
  cp /home/smarton/fasth3/data/flash/SHA256SUMS.fl2va_bf16 $S/in/SHA256SUMS.flash
  cp /home/smarton/models/minimax-h3/SHA256SUMS $S/in/SHA256SUMS.minimax-h3
  printf '%s  %s\n' 97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
    9297f4505bfdef59c3014d11274411809c19b0abfe26161cab2b425a696df447 minimax_h3_hyperflow_8step_v1.0.safetensors > $S/in/SHA256SUMS.adapters
  (cd $S && find in bin tasks -type f | sort | xargs sha256sum > $S/SHA256SUMS.small)
  "${RS[@]}" $S/in $S/bin $S/tasks $S/tree-${SHA:0:12} $S/SHA256SUMS.small $BOX:$T/
  $SSH $BOX "cd $T && sha256sum -c --quiet SHA256SUMS.small && cat tree-${SHA:0:12}/COMMIT && touch DONE-small"
  ;;
tree)
  # another commit's Python tree beside the tip's, for jobs with T1588_TREE=tree-<12 hex>: only when the build serves it
  # With a build key (a finished fasth3-build folder on blx04, sent with `build <key>`) the tree carries a BUILD file
  # and job1588.sh runs it on build-<key>; then on the box: bin/box1588.sh check tree-<12 hex> <key>.
  C=$(git -C $G rev-parse --verify "${2:?commit}^{commit}"); W=$S/tree-${C:0:12}
  K=${3:-f1d42f712847}; BK=/home/smarton/fasth3/data/builds/$K
  case $K in *[!0-9a-f]*) echo "tree: bad build key"; exit 2 ;; esac
  [ -e $BK/.fh-build-ok ] || { echo "tree: no finished build $BK"; exit 3; }
  git -C $BK diff --quiet $C -- ttnn tt_metal || { echo "tree: $C changes ttnn or tt_metal against the build $K: it needs its own build"; exit 3; }
  if [ ! -e $W/COMMIT ]; then
    rm -rf $W.new; mkdir -p $W.new
    git -C $G archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
    [ $K = f1d42f712847 ] || echo $K > $W.new/BUILD
    echo $C > $W.new/COMMIT; mv $W.new $W
  fi
  "${RS[@]}" $W $BOX:$T/
  $SSH $BOX "cat $T/tree-${C:0:12}/COMMIT; cat $T/tree-${C:0:12}/BUILD 2> /dev/null || true"
  ;;
build)
  # build [<build key>]: a finished fasth3-build folder of blx04 (read only here), copied to build-<key> on the box
  K=${2:-f1d42f712847}; BK=/home/smarton/fasth3/data/builds/$K; M=DONE-build; [ $K = f1d42f712847 ] || M=DONE-build-$K
  case $K in *[!0-9a-f]*) echo "build: bad build key"; exit 2 ;; esac
  [ -e $BK/.fh-build-ok ] || { echo "build: no finished build $BK"; exit 3; }
  "${RS[@]}" --exclude=/.git --exclude=/.cpmcache --exclude=/tech_reports --exclude=/docs --exclude=/tt-train \
    --exclude=/models --exclude=/tests --exclude=/tt-project --exclude=/build_Release/_deps \
    --exclude=/build_Release/CMakeFiles --exclude='__pycache__' \
    $BK/ $BOX:$T/build-$K/
  $SSH $BOX "cd $T/build-$K && ls ttnn/ttnn/_ttnn.so build_Release/lib | head -3 && du -sh . | cut -f1 && touch $T/$M"
  ;;
weights)
  # Flash and the base parts a Flash clip loads: fetched on the box from public Hugging Face, checked against blx04's lists
  X="$SSH -o ServerAliveInterval=30 $BOX $T/bin/box1588.sh"
  $X fetch flash; $X sha SHA256SUMS.flash models/flash flash
  $X fetch base
  "${RS[@]}" $H3/model_index.json $H3/modular_model_index.json $BOX:$T/models/minimax-h3/
  $X sha SHA256SUMS.minimax-h3 models/minimax-h3 base base
  ;;
more)
  # what HyperFlow 8-step and H3 LightX2V load beside those: the base transformer (Hugging Face) and the two adapters (blx04)
  X="$SSH -o ServerAliveInterval=30 $BOX $T/bin/box1588.sh"
  $X fetch transformer; $X sha SHA256SUMS.minimax-h3 models/minimax-h3 transformer transformer
  $SSH $BOX "mkdir -p $T/models/lightx2v-h3-turbo"
  "${RS[@]}" /home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
    /home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors $BOX:$T/models/lightx2v-h3-turbo/
  $X sha SHA256SUMS.adapters models/lightx2v-h3-turbo adapters
  ;;
*) echo "small, build, weights or more"; exit 2 ;;
esac
