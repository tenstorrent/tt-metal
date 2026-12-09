#!/bin/bash
# t1588, box side (yyz2-d30u08): venv, import check, sha256 checks. CPU and disk only: opens no device, takes no lock.
# Usage: box1588.sh venv | check | sha <list under in/> <folder under the lane> <marker> [regex of the list's lines]
set -uo pipefail
T=/mnt/raid/smarton/fasth3-d30u08; B=$T/build-f1d42f712847; W=$T/tree-ba296b215de6
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "box1588: this is $(hostname -s), not yyz2-d30u08"; exit 2; }
LOW="nice -n 19 ionice -c3 taskset -c 60-63"
CLEAN="env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp LANG=C.UTF-8 GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0"
case ${1:?venv, check or sha} in
venv)
  [ -e $T/DONE-venv ] && { echo "venv: already done"; exit 0; }
  rm -rf $T/venv
  $LOW $CLEAN uv venv -q --python /usr/bin/python3.10 $T/venv || exit 3
  $LOW $CLEAN UV_CACHE_DIR=$T/uv-cache uv pip install -q --python $T/venv/bin/python --no-deps \
    --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu -r $T/in/req.txt || exit 4
  $T/venv/bin/python -I -c 'import torch, numpy, pytest; print("VENV_OK torch", torch.__version__)' && touch $T/DONE-venv
  ;;
check)
  mkdir -p $T/tmp/check/jit
  $LOW env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp LANG=C.UTF-8 TT_VISIBLE_DEVICES= \
    W=$W B=$B LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/tmp/check/jit \
    $T/venv/bin/python -I -B $T/bin/imp.py > $T/tmp/check/imp.log 2>&1
  rc=$?; grep -a IMPORT_OK $T/tmp/check/imp.log | cut -c1-200 || tail -n 12 $T/tmp/check/imp.log | cut -c1-240
  [ $rc = 0 ] && grep -aq IMPORT_OK $T/tmp/check/imp.log && touch $T/DONE-check
  exit $rc
  ;;
sha)
  L=$T/in/${2:?list}; D=$T/${3:?folder}; M=$T/DONE-${4:?marker}
  [ -e $M ] && { echo "sha $4: already done"; exit 0; }
  cd $D || exit 3
  F=$T/tmp/sha-$4.list; grep -E -- "${5:-.}" $L > $F; n=$(grep -c . $F)
  [ "$n" -ge 1 ] || { echo "sha $4: no line of $2 matches"; exit 3; }
  if $LOW sha256sum -c --quiet $F; then echo "SHA_OK $4: $n files equal blx04's list"; touch $M; else echo "SHA_BAD $4"; exit 5; fi
  ;;
*) echo "venv, check or sha"; exit 2 ;;
esac
