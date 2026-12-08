#!/bin/bash
# readp1487.sh [D]: the read of the second commit's device job (form p0c, label v1tp). CPU only: run it through
# harness/bin/fasth3-cpu. Byte lines, seconds, the rule's rows on the raw export and on the pinned export (readp1487.py),
# then the device clip against the tree's own trim on CPU (readp1487e.py, with the t1140-land build).
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
F=/home/smarton/fasth3; SRC=${1:-$F/data/t1487}; X=${2:-$F/private/erosmax-colour/t1487/device-p0c}
WT=$F/tt-metal/tt-project/worktrees; B=$WT/t1140-land
mkdir -p $X
{
  $PY -I $D/readp1487.py $SRC $X; echo "readp1487.py rc $?"
  TT_METAL_HOME=$B LD_LIBRARY_PATH=$B/build_Release/lib PYTHONPATH=$WT/t1487-p0c:$B/ttnn:$B/tools \
    $PY $D/readp1487e.py $WT/t1487-p0c $SRC 2>&1 | grep -v "^$" | tail -4; echo "readp1487e.py rc ${PIPESTATUS[0]}"
  echo "READP1487 done"
} 2>&1 | tee $X/read.txt
