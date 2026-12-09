#!/bin/bash
# t1598, blx04 side: stages FastH3's lane on f202 (om-f2-gbh02, a TYO2 serving box of sulphur's). CPU and disk only: it
# opens no device and submits nothing. It writes only inside the lane folder: `T=` of lane1598.env, set by hand from
# sulphur's answer to note d7746a026831224b (question a). While T is empty every mode but `prep` exits 75.
# Run each box mode under the box lock, a long one detached:
#   ttp lock f202 -- tt-project/t1598/stage1598.sh small
#   ttp detach stage1598-build --lock f202 -- tt-project/t1598/stage1598.sh build
# and record it in the ledger in the same run: `ttp machines change add f202 "<what and why>" --undo "<cmd>" ...`.
# Usage: stage1598.sh prep | lane | small | build | tree <commit> | box <box1598.sh arguments> | weights-fetch
#        | adapters | route <broker|yield>
# Weights sulphur lets us read in place: `stage1598.sh box link <list> <sulphur's folder> <lane folder> [@base]`, then
# `stage1598.sh box sha ...` (a link is kept only when its sha256 equals blx04's list).
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; G=/home/smarton/fasth3/tt-metal
. $P/t1598/lane1598.env
S=/home/smarton/fasth3/data/t1598/stage
B0=/home/smarton/fasth3/data/builds/$BUILD; H3=/home/smarton/models/minimax-h3
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
MODE=${1:?prep, lane, small, build, tree, box, weights-fetch, adapters or route}
prep() {  # the small stage on blx04: tree of the tip, driver, cases, frames, lists, our scripts. Nothing leaves blx04.
  mkdir -p $S/in/frames $S/bin $S/tasks
  local W=$S/tree-${SHA:0:12}
  if [ ! -e $W/COMMIT ]; then
    rm -rf $W.new; mkdir -p $W.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
    echo $SHA > $W.new/COMMIT; mv $W.new $W
  fi
  git -C $B0 diff --quiet $SHA -- ttnn tt_metal   # the build's sources are the tip's
  cp $P/t1598/drive_flash1598.py $S/in/drive_flash.py   # t1593's driver plus the stop path of 12-09 (stop file, handlers at import, no kill)
  echo T1588_BUILD=1 > $S/tasks/build.env
  cp $P/t1526/cases1526.json $S/in/cases.json
  cp /home/smarton/fasth3/data/t1444/frames/ex4-first.png /home/smarton/fasth3/data/t1444/frames/ex4-last.png $S/in/frames/
  cp $P/t1452/req1452.txt $S/in/req.txt
  cp $P/t1452/imp1452.py $S/bin/imp.py
  cp $P/t1598/box1598.sh $P/t1598/job1598.sh $P/t1598/gate1598.sh $S/bin/
  cp /home/smarton/fasth3/data/flash/SHA256SUMS.fl2va_bf16 $S/in/SHA256SUMS.flash
  cp /home/smarton/models/minimax-h3/SHA256SUMS $S/in/SHA256SUMS.minimax-h3
  printf '%s  %s\n' 97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
    9297f4505bfdef59c3014d11274411809c19b0abfe26161cab2b425a696df447 minimax_h3_hyperflow_8step_v1.0.safetensors > $S/in/SHA256SUMS.adapters
  (cd $S && find in bin tasks -type f | sort | xargs sha256sum > $S/SHA256SUMS.small)
  echo "PREP_OK $S: tree $(cut -c1-12 $W/COMMIT), $(grep -c . $S/SHA256SUMS.small) small files, $(du -sh $S | cut -f1)"
}
if [ $MODE = prep ]; then prep; exit 0; fi
[ -n "$T" ] || { echo "stage1598: T is empty in lane1598.env (the folder from sulphur's answer): nothing is written on f202"; exit 75; }
case $T in /*) ;; *) echo "stage1598: T must be an absolute path"; exit 2 ;; esac
case $T in *..*|*[!A-Za-z0-9_./-]*|/|/srv|/srv/ltx|/srv/ltx/smarton|/home|/home/smarton|/home/sulphur*|/opt*) echo "stage1598: T=$T is not a folder of our own"; exit 2 ;; esac
X="$SSH -o ServerAliveInterval=30 $BOX $T/bin/box1598.sh"
ours="[ \"\$(hostname -s)\" = $HOST_S ] && grep -qx 'T=$T' $T/lane.env"
case $MODE in
lane)
  # the folder itself: made only when it does not exist yet, is empty, or is already ours (its lane.env names it)
  $SSH $BOX "set -e; [ \"\$(hostname -s)\" = $HOST_S ]
    if [ -e $T ] && [ ! -e $T/lane.env ] && [ -n \"\$(ls -A $T 2> /dev/null | head -n 1)\" ]; then echo 'lane: $T exists, is not empty and is not ours'; exit 3; fi
    mkdir -p $T && cat > $T/lane.env.new && mv $T/lane.env.new $T/lane.env && df -h --output=avail $T | tail -n 1 && echo LANE_OK $T" < $P/t1598/lane1598.env
  ;;
small)
  prep
  $SSH $BOX "$ours"
  "${RS[@]}" $S/in $S/bin $S/tasks $S/tree-${SHA:0:12} $S/SHA256SUMS.small $BOX:$T/
  $SSH $BOX "cd $T && sha256sum -c --quiet SHA256SUMS.small && cat tree-${SHA:0:12}/COMMIT && touch DONE-small"
  ;;
tree)
  # another commit's Python tree beside the tip's: only when the build serves it
  C=$(git -C $G rev-parse --verify "${2:?commit}^{commit}"); W=$S/tree-${C:0:12}
  git -C $B0 diff --quiet $C -- ttnn tt_metal || { echo "tree: $C changes ttnn or tt_metal against the build $BUILD: it needs its own build"; exit 3; }
  if [ ! -e $W/COMMIT ]; then
    rm -rf $W.new; mkdir -p $W.new
    git -C $G archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
    echo $C > $W.new/COMMIT; mv $W.new $W
  fi
  $SSH $BOX "$ours"
  "${RS[@]}" $W $BOX:$T/
  $SSH $BOX "cat $T/tree-${C:0:12}/COMMIT"
  ;;
build)
  # blx04's build of the tip, copied (no compile on the box); CMake's object folders stay on blx04. Low priority on
  # both ends: the box serves users.
  $SSH $BOX "$ours"
  nice -n 19 rsync -a --partial -z --compress-choice=zstd --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" \
    --exclude=CMakeFiles --exclude=/.git --exclude=/.cpmcache --exclude=/tech_reports --exclude=/docs --exclude=/tt-train \
    --exclude=/models --exclude=/tests --exclude=/tt-project --exclude=/build_Release/_deps \
    --exclude=/build_Release/CMakeFiles --exclude='__pycache__' \
    $B0/ $BOX:$T/build-$BUILD/
  $SSH $BOX "cd $T/build-$BUILD && ls ttnn/ttnn/_ttnn.so build_Release/lib | head -3 && du -sh . | cut -f1 && touch $T/DONE-build"
  ;;
box)
  shift; $X "$@"   # venv, check, link ..., fetch ..., sha ...: all CPU and disk, inside the lane folder
  ;;
weights-fetch)
  # only where sulphur's copies may not be linked: Flash and the base parts a Flash clip loads, from public Hugging
  # Face with no token, checked against blx04's lists
  $X fetch flash; $X sha SHA256SUMS.flash models/flash flash
  $X fetch base
  "${RS[@]}" $H3/model_index.json $H3/modular_model_index.json $BOX:$T/models/minimax-h3/
  $X sha SHA256SUMS.minimax-h3 models/minimax-h3 base @base
  ;;
adapters)
  # the two step adapters, from blx04 (0.9 G), where sulphur's folder has no copy with the same sha256
  $SSH $BOX "$ours && mkdir -p $T/models/lightx2v-h3-turbo"
  "${RS[@]}" /home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
    /home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors $BOX:$T/models/lightx2v-h3-turbo/
  $X sha SHA256SUMS.adapters models/lightx2v-h3-turbo adapters
  ;;
route)
  # how a FastH3 job enters this box, exactly as sulphur's answer to question (c) names it: the broker itself, or
  # sulphur's own yield_submit.py. Without this file gate1598.sh submits nothing.
  R=${2:?broker or yield}
  case $R in broker|yield) ;; *) echo "route: broker or yield"; exit 2 ;; esac
  echo "route=$R" | $SSH $BOX "$ours && cat > $T/ROUTE.new && mv $T/ROUTE.new $T/ROUTE && cat $T/ROUTE"
  ;;
*) echo "prep, lane, small, build, tree, box, weights-fetch, adapters or route"; exit 2 ;;
esac
