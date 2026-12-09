#!/bin/bash
# t1594, blx04 side: what yyz2-d26u08 gets from blx04 (driver, cases, frames, lists, scripts; the two adapters).
# The tree is fetched from GitHub and built on the box, the big weights come from Hugging Face on the box (box1594.sh).
# Usage: stage1594.sh small|adapters|tree <commit>|task <file>   (CPU and disk only: no device, no lock)
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project
S=/home/smarton/fasth3/data/t1594/stage
BOX=yyz2-d26u08; T=/home/smarton/fasth3-d26u08; H3=/home/smarton/models/minimax-h3
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
case ${1:?small or adapters} in
small)
  rm -rf $S; mkdir -p $S/in/frames $S/in/h3-index $S/bin $S/tasks
  cp $P/t1594/drive_flash1594.py $S/in/drive_flash.py
  echo T1594_BUILD=1 > $S/tasks/build.env
  cp $P/t1526/cases1526.json $S/in/cases.json
  cp /home/smarton/fasth3/data/t1444/frames/ex4-first.png /home/smarton/fasth3/data/t1444/frames/ex4-last.png $S/in/frames/
  cp $P/t1452/req1452.txt $S/in/req.txt
  cp $P/t1452/imp1452.py $S/bin/imp.py
  cp $P/t1594/box1594.sh $P/t1594/job1594.sh $S/bin/
  cp $H3/model_index.json $H3/modular_model_index.json $S/in/h3-index/
  cp /home/smarton/fasth3/data/flash/SHA256SUMS.fl2va_bf16 $S/in/SHA256SUMS.flash
  cp /home/smarton/models/minimax-h3/SHA256SUMS $S/in/SHA256SUMS.minimax-h3
  printf '%s  %s\n' 97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
    9297f4505bfdef59c3014d11274411809c19b0abfe26161cab2b425a696df447 minimax_h3_hyperflow_8step_v1.0.safetensors > $S/in/SHA256SUMS.adapters
  (cd $S && find in bin tasks -type f | sort | xargs sha256sum > $S/SHA256SUMS.small)
  "${RS[@]}" $S/in $S/bin $S/tasks $S/SHA256SUMS.small $BOX:$T/
  $SSH $BOX "cd $T && sha256sum -c --quiet SHA256SUMS.small && touch DONE-small && echo SMALL_OK \$(wc -l < SHA256SUMS.small) files"
  ;;
tree)
  # another commit's Python tree beside the tip's, for jobs with T1594_TREE=tree-<12 hex> in their tasks/ file:
  # only when the build on the box (ltx-rt ba296b215de6) serves it, that is no change under ttnn or tt_metal
  G=/home/smarton/fasth3/tt-metal; TIP=ba296b215de653fbed0076d0a75e3e1915e176db
  C=$(git -C $G rev-parse --verify "${2:?commit}^{commit}"); W=/home/smarton/fasth3/data/t1594/tree-${C:0:12}
  git -C $G diff --quiet $TIP $C -- ttnn tt_metal || { echo "tree: $C changes ttnn or tt_metal against the box's build of ${TIP:0:12}: it needs its own build"; exit 3; }
  if [ ! -e $W/COMMIT ]; then
    rm -rf $W.new; mkdir -p $W.new
    git -C $G archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
    echo $C > $W.new/COMMIT; mv $W.new $W
  fi
  "${RS[@]}" $W $BOX:$T/
  echo "TREE_OK tree-${C:0:12} $($SSH $BOX "cat $T/tree-${C:0:12}/COMMIT")"
  ;;
task)
  # a job's KEY=VALUE file (request keys, T1594_TREE=...) into tasks/ on the box, named as given
  F=${2:?file}; [ -f "$F" ] || { echo "task: no file $F"; exit 3; }
  "${RS[@]}" "$F" $BOX:$T/tasks/$(basename "$F") && echo "TASK_OK tasks/$(basename "$F")"
  ;;
adapters)
  # the two step adapters (LightX2V 4-step, HyperFlow 8-step): no public source of the same bytes is on record, so from blx04
  $SSH $BOX "mkdir -p $T/models/lightx2v-h3-turbo"
  "${RS[@]}" /home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
    /home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors $BOX:$T/models/lightx2v-h3-turbo/
  $SSH -o ServerAliveInterval=30 $BOX $T/bin/box1594.sh sha SHA256SUMS.adapters models/lightx2v-h3-turbo adapters
  ;;
*) echo "small or adapters"; exit 2 ;;
esac
