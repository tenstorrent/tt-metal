#!/bin/bash
# t744: run cmp744.py on blx06 (CPU only, no device; the script goes over ssh stdin, nothing is staged there) with
# post731e.sh's env, then bring data/t731e/cmp back to blx04. Exit: the compare's.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
P=/home/smarton/fasth3/tt-metal; W=$P/tt-project/worktrees/t702; R=/home/smarton/fasth3/data/t731e
S="ssh -o BatchMode=yes -o ConnectTimeout=20 g14blx06"
$S "source $P/python_env/bin/activate && export LD_LIBRARY_PATH=$W/build_Release/lib TT_METAL_HOME=$W \
  PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp T702_ROOT=$R && mkdir -p $R/tmp $R/cmp && cd $R && \
  ionice -c3 nice -n 15 python -u -" < $D/cmp744.py; rc=$?
echo "[post744] cmp rc=$rc"
rsync -a --exclude='*.npy' -e "ssh -o BatchMode=yes -o ConnectTimeout=20" g14blx06:$R/cmp/ $R/cmp/ || echo "[post744] fetch rc=$?"
exit $rc
