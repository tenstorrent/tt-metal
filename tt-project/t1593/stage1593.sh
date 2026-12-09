#!/bin/bash
# t1593, blx04 side: the small stage for yyz2-c21u08 (tree of the tip, driver, cases, frames, lists) and its send.
# Usage: stage1593.sh small|build|tree <commit>|weights|more   (CPU and disk only: no device, no lock)
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; G=/home/smarton/fasth3/tt-metal
S=/home/smarton/fasth3/data/t1593/stage; SHA=ba296b215de653fbed0076d0a75e3e1915e176db
B0=/home/smarton/fasth3/data/builds/f1d42f712847
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; H3=/home/smarton/models/minimax-h3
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
  cp $P/t1593/drive_flash1593.py $S/in/drive_flash.py
  mkdir -p $S/tasks; echo T1588_BUILD=1 > $S/tasks/build.env
  cp $P/t1526/cases1526.json $S/in/cases.json
  cp /home/smarton/fasth3/data/t1444/frames/ex4-first.png /home/smarton/fasth3/data/t1444/frames/ex4-last.png $S/in/frames/
  cp $P/t1452/req1452.txt $S/in/req.txt
  cp $P/t1452/imp1452.py $S/bin/imp.py
  cp $P/t1593/box1593.sh $P/t1593/job1593.sh $S/bin/
  cp /home/smarton/fasth3/data/flash/SHA256SUMS.fl2va_bf16 $S/in/SHA256SUMS.flash
  cp /home/smarton/models/minimax-h3/SHA256SUMS $S/in/SHA256SUMS.minimax-h3
  printf '%s  %s\n' 97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
    9297f4505bfdef59c3014d11274411809c19b0abfe26161cab2b425a696df447 minimax_h3_hyperflow_8step_v1.0.safetensors > $S/in/SHA256SUMS.adapters
  (cd $S && find in bin tasks -type f | sort | xargs sha256sum > $S/SHA256SUMS.small)
  "${RS[@]}" $S/in $S/bin $S/tasks $S/tree-${SHA:0:12} $S/SHA256SUMS.small $BOX:$T/
  $SSH $BOX "cd $T && sha256sum -c --quiet SHA256SUMS.small && cat tree-${SHA:0:12}/COMMIT && touch DONE-small"
  ;;
tree)
  # another commit's Python tree beside the tip's, for jobs with T1593_TREE=tree-<12 hex>: only when the build serves it
  # (tree <commit> <key>: a commit that another build on the box serves, build1593.sh's build-<key>, for jobs that
  # also carry T1593_BUILD=build-<key>)
  C=$(git -C $G rev-parse --verify "${2:?commit}^{commit}"); W=$S/tree-${C:0:12}
  if [ -n "${3:-}" ]; then
    K=$($P/harness/bin/fasth3-build --key $C | awk 'END {print $1}')
    [ "$K" = "$3" ] || { echo "tree: $C has the build key $K, not $3"; exit 3; }
  else
    git -C $B0 diff --quiet $C -- ttnn tt_metal || { echo "tree: $C changes ttnn or tt_metal against the build f1d42f712847: it needs its own build"; exit 3; }
  fi
  if [ ! -e $W/COMMIT ]; then
    rm -rf $W.new; mkdir -p $W.new
    git -C $G archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
    echo $C > $W.new/COMMIT; mv $W.new $W
  fi
  "${RS[@]}" $W $BOX:$T/
  $SSH $BOX "cat $T/tree-${C:0:12}/COMMIT"
  ;;
build)
  # the receiver at best-effort io, not idle class (the weight fetch on the box starves an idle-class writer); CMake's
  # object folders (761 M of compile intermediates under build_Release) stay on blx04
  nice -n 19 rsync -a --partial -z --compress-choice=zstd --rsync-path="nice -n 19 ionice -c2 -n7 rsync" -e "$SSH" \
    --exclude=CMakeFiles --exclude=/.git --exclude=/.cpmcache --exclude=/tech_reports --exclude=/docs --exclude=/tt-train \
    --exclude=/models --exclude=/tests --exclude=/tt-project --exclude=/build_Release/_deps \
    --exclude=/build_Release/CMakeFiles --exclude='__pycache__' \
    $B0/ $BOX:$T/build-f1d42f712847/
  $SSH $BOX "cd $T/build-f1d42f712847 && ls ttnn/ttnn/_ttnn.so build_Release/lib | head -3 && du -sh . | cut -f1 && touch $T/DONE-build"
  ;;
bin)
  # only the box-side scripts and the tip's env file, again (rsync renames each over the old one); the inputs stay
  mkdir -p $S/bin $S/tasks
  cp $P/t1593/box1593.sh $P/t1593/job1593.sh $P/t1593/build1593.sh $S/bin/
  # the lane's tip tree: `bin tree-<12 hex>` names another staged tree of build-a29b7b89691c
  TT=${2:-tree-77a54c85f2b5}; [[ $TT =~ ^tree-[0-9a-f]{12}$ ]] || { echo "bin: not a tree name: $TT"; exit 3; }
  $SSH $BOX "test -s $T/$TT/COMMIT" || { echo "bin: no staged $TT on the box"; exit 3; }
  printf '%s\n' T1593_TREE=$TT T1593_BUILD=build-a29b7b89691c > $S/tasks/t1593-tip.env
  (cd $S && sha256sum bin/box1593.sh bin/job1593.sh bin/build1593.sh tasks/t1593-tip.env > $S/SHA256SUMS.bin)
  "${RS[@]}" $S/bin/box1593.sh $S/bin/job1593.sh $S/bin/build1593.sh $BOX:$T/bin/
  "${RS[@]}" $S/tasks/t1593-tip.env $BOX:$T/tasks/
  "${RS[@]}" $S/SHA256SUMS.bin $BOX:$T/
  $SSH $BOX "cd $T && sha256sum -c --quiet SHA256SUMS.bin && bash -n bin/job1593.sh && bash -n bin/build1593.sh && echo BIN_OK"
  ;;
weights)
  # Flash and the base parts a Flash clip loads: fetched on the box from public Hugging Face, checked against blx04's lists
  X="$SSH -o ServerAliveInterval=30 $BOX $T/bin/box1593.sh"
  $X fetch flash; $X sha SHA256SUMS.flash models/flash flash
  $X fetch base
  "${RS[@]}" $H3/model_index.json $H3/modular_model_index.json $BOX:$T/models/minimax-h3/
  $X sha SHA256SUMS.minimax-h3 models/minimax-h3 base @base
  ;;
more)
  # what HyperFlow 8-step and H3 LightX2V load beside those: the base transformer (Hugging Face) and the two adapters (blx04)
  X="$SSH -o ServerAliveInterval=30 $BOX $T/bin/box1593.sh"
  $X fetch transformer; $X sha SHA256SUMS.minimax-h3 models/minimax-h3 transformer @transformer
  $SSH $BOX "mkdir -p $T/models/lightx2v-h3-turbo"
  "${RS[@]}" /home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
    /home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors $BOX:$T/models/lightx2v-h3-turbo/
  $X sha SHA256SUMS.adapters models/lightx2v-h3-turbo adapters
  ;;
*) echo "small, build, weights or more"; exit 2 ;;
esac
