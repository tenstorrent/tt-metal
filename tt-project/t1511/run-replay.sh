#!/bin/bash
# run-replay.sh <build copy dir> <out dir> [cases]: task 1511's replay of the dumped Flash calls, lazy off and on (one blx04 broker job).
# Writes <out>/test.log, <out>/<case>-{exact,lazy}.pt and <out>/rc (the pytest exit code; the wait probe reads it).
L=${1:?build copy}; O=${2:?out dir}; C=${3:-}
S=$(cd "$(dirname "$0")" && pwd)
mkdir -p $O /home/smarton/fasth3/data/t1511/tmp; rm -f $O/rc
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export TT_METAL_HOME=$L PYTHONPATH=$L:$L/ttnn:$L/tools LD_LIBRARY_PATH=$L/build_Release/lib TT_METAL_CACHE=/home/smarton/fasth3/data/t1511/jit-lazytest \
  PYTHONDONTWRITEBYTECODE=1 TMPDIR=/home/smarton/fasth3/data/t1511/tmp HOME=$O T1511_REPLAY_OUT=$O
[ -z "$C" ] || export T1511_REPLAY=$C
unset CI SLURM_JOB_ID
mkdir -p $L/tt-project/t1511 && cp $S/test_replay_flash1511.py $S/emul1511.py $L/tt-project/t1511/ || exit 3
cd $L || exit 3
echo "start $(date -u +%T) $(git rev-parse --short HEAD) kernel sha $(sha256sum ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/compute_streaming.hpp | cut -c1-12)" > $O/test.log
timeout --foreground -k 10 540 python -u -m pytest -svv -p no:cacheprovider tt-project/t1511/test_replay_flash1511.py >> $O/test.log 2>&1
rc=$?; echo "end $(date -u +%T) rc=$rc" >> $O/test.log; echo $rc > $O/rc; exit $rc
