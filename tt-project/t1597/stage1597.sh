#!/bin/bash
# t1597, blx04 side: what f201 gets from blx04 (driver, cases, frames, lists, scripts; the Python tree of the tip; the
# build copy; the two step adapters; the upscaler) and the box-side steps it starts (box1597.sh: venv, weights from
# Hugging Face, sha256 checks, import check). CPU, disk and network only: no device, no lock. Every step is skipped
# when its DONE marker is on the box, so a rerun resumes.
# Usage: stage1597.sh small|tree [<commit>]|build|adapters|upscaler|task <file>|all
#   ttp detach setup1597 --idle-ok "waits on copies to f201 and its downloads" -- tt-project/t1597/stage1597.sh all
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; G=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t1597; S=$D/stage
BOX=f201; T=/home/smarton/fasth3-f201; H3=/home/smarton/models/minimax-h3
B0=/home/smarton/fasth3/data/builds/f1d42f712847; TIP=ba296b215de653fbed0076d0a75e3e1915e176db
UP=/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30"
RS=(nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
ME=$P/t1597/stage1597.sh
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
has() { $SSH $BOX "test -e $T/DONE-$1"; }
case ${1:?small, tree, build, adapters, upscaler, task or all} in
small)
  rm -rf $S; mkdir -p $S/in/frames $S/in/h3-index $S/bin $S/tasks
  cp $P/t1597/drive_flash1597.py $S/in/drive_flash.py
  echo T1597_BUILD=1 > $S/tasks/build.env
  cp $P/t1526/cases1526.json $S/in/cases.json
  cp /home/smarton/fasth3/data/t1444/frames/ex4-first.png /home/smarton/fasth3/data/t1444/frames/ex4-last.png $S/in/frames/
  cp $P/t1452/req1452.txt $S/in/req.txt
  cp $P/t1452/imp1452.py $S/bin/imp.py
  cp $P/t1597/box1597.sh $P/t1597/job1597.sh $S/bin/
  cp $H3/model_index.json $H3/modular_model_index.json $S/in/h3-index/
  cp /home/smarton/fasth3/data/flash/SHA256SUMS.fl2va_bf16 $S/in/SHA256SUMS.flash
  cp /home/smarton/models/minimax-h3/SHA256SUMS $S/in/SHA256SUMS.minimax-h3
  printf '%s  %s\n' 97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
    9297f4505bfdef59c3014d11274411809c19b0abfe26161cab2b425a696df447 minimax_h3_hyperflow_8step_v1.0.safetensors > $S/in/SHA256SUMS.adapters
  printf '%s  %s\n' e45171c819d6e80b288ec10b164160632a0da661833174d5d4d1818e3defe4e9 upscaler.safetensors > $S/in/SHA256SUMS.upscaler
  (cd $S && find in bin tasks -type f | sort | xargs sha256sum > $S/SHA256SUMS.small)
  "${RS[@]}" $S/in $S/bin $S/tasks $S/SHA256SUMS.small $BOX:$T/
  $SSH $BOX "cd $T && sha256sum -c --quiet SHA256SUMS.small && touch DONE-small && echo SMALL_OK \$(wc -l < SHA256SUMS.small) files"
  ;;
tree)
  # the Python tree of a commit (the tip by default) as its own folder tree-<12 hex>; another commit only when the
  # build copy on the box (the tip's ttnn and tt_metal) serves it
  C=$(git -C $G rev-parse --verify "${2:-$TIP}^{commit}"); W=$D/tree-${C:0:12}
  git -C $G diff --quiet $TIP $C -- ttnn tt_metal || { echo "tree: $C changes ttnn or tt_metal against the box's build of ${TIP:0:12}: it needs its own build"; exit 3; }
  if [ ! -e $W/COMMIT ]; then
    rm -rf $W.new; mkdir -p $W.new
    git -C $G archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
    echo $C > $W.new/COMMIT; mv $W.new $W
  fi
  "${RS[@]}" $W $BOX:$T/
  echo "TREE_OK tree-${C:0:12} $($SSH $BOX "cat $T/tree-${C:0:12}/COMMIT && touch $T/DONE-tree")"
  ;;
build)
  # blx04's build of the tip's ttnn and tt_metal (key f1d42f712847), without what a run does not read
  has build && { echo "build: already done"; exit 0; }
  git -C $B0 diff --quiet $TIP -- ttnn tt_metal 2> /dev/null || echo "build: note, $B0 is not a checkout of the tip's ttnn and tt_metal by git's read"
  "${RS[@]}" -z --exclude=/.git --exclude=/.cpmcache --exclude=/tech_reports --exclude=/docs --exclude=/tt-train \
    --exclude=/models --exclude=/tests --exclude=/tt-project --exclude=/build_Release/_deps \
    --exclude=/build_Release/CMakeFiles --exclude='__pycache__' $B0/ $BOX:$T/build-f1d42f712847/
  $SSH $BOX "cd $T/build-f1d42f712847 && ls ttnn/ttnn/_ttnn.so build_Release/lib | head -n 3 && du -sh . | cut -f1 && touch $T/DONE-build"
  ;;
adapters)
  # the two step adapters (LightX2V 4-step, HyperFlow 8-step): no public source of the same bytes is on record, so from blx04
  has adapters && { echo "adapters: already done"; exit 0; }
  $SSH $BOX "mkdir -p $T/models/lightx2v-h3-turbo"
  "${RS[@]}" /home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
    /home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors $BOX:$T/models/lightx2v-h3-turbo/
  $SSH $BOX $T/bin/box1597.sh sha SHA256SUMS.adapters models/lightx2v-h3-turbo adapters
  ;;
upscaler)
  # the learned latent upscaler of the two-pass recipe (MINIMAX_H3_LOWRES_UPSCALER), from blx04
  has upscaler && { echo "upscaler: already done"; exit 0; }
  $SSH $BOX "mkdir -p $T/models/upscaler"
  "${RS[@]}" $UP $BOX:$T/models/upscaler/upscaler.safetensors
  $SSH $BOX $T/bin/box1597.sh sha SHA256SUMS.upscaler models/upscaler upscaler
  ;;
task)
  # a job's KEY=VALUE file (request keys, T1597_TREE=tree-<12 hex>) into tasks/ on the box, named as given
  F=${2:?file}; [ -f "$F" ] || { echo "task: no file $F"; exit 3; }
  "${RS[@]}" "$F" $BOX:$T/tasks/$(basename "$F") && echo "TASK_OK tasks/$(basename "$F")"
  ;;
all)
  set +e
  mkdir -p $D
  say "small: $($ME small 2>&1 | tail -n 1 | cut -c1-200)"
  say "upscaler: $($ME upscaler 2>&1 | tail -n 1 | cut -c1-200)"
  say "venv: $($SSH $BOX $T/bin/box1597.sh venv 2>&1 | tail -n 1 | cut -c1-200)"
  # the weights come from Hugging Face on the box, beside the copies from blx04
  ( $SSH $BOX "mkdir -p $T/tmp && flock -n $T/tmp/weights.lock $T/bin/box1597.sh weights" > $D/weights.log 2>&1; echo "weights rc $?" >> $D/weights.log ) &
  say "tree: $($ME tree 2>&1 | tail -n 1 | cut -c1-200)"
  say "build: $($ME build 2>&1 | tail -n 1 | cut -c1-200)"
  say "check: $($SSH $BOX $T/bin/box1597.sh check 2>&1 | tail -n 3 | cut -c1-200 | tr '\n' ' ')"
  say "adapters: $($ME adapters 2>&1 | tail -n 1 | cut -c1-200)"
  wait
  say "weights: $(tail -n 4 $D/weights.log | cut -c1-200 | tr '\n' ' ')"
  M=$($SSH $BOX "cd $T && ls | grep '^DONE-' | tr '\n' ' '")
  say "SETUP_END $M"
  n=0; for k in small tree build venv check flash base transformer adapters upscaler; do case " $M" in *" DONE-$k "*) n=$((n + 1)) ;; esac; done
  [ $n = 10 ]
  ;;
*) echo "small, tree, build, adapters, upscaler, task or all"; exit 2 ;;
esac
