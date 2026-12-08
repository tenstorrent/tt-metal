#!/bin/bash
# run-lazytest.sh <build copy dir> <out dir> [pytest -k expr]: task 1511's lazy-vs-exact ring SDPA device test (one blx04 broker job).
# Writes <out>/test.log and <out>/rc (the pytest exit code; the wait probe reads it).
L=${1:?build copy}; O=${2:?out dir}; K=${3:-}
mkdir -p $O /home/smarton/fasth3/data/t1511/tmp; rm -f $O/rc
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export TT_METAL_HOME=$L PYTHONPATH=$L:$L/ttnn:$L/tools LD_LIBRARY_PATH=$L/build_Release/lib TT_METAL_CACHE=/home/smarton/fasth3/data/t1511/jit-lazytest \
  PYTHONDONTWRITEBYTECODE=1 TMPDIR=/home/smarton/fasth3/data/t1511/tmp HOME=$O
unset CI SLURM_JOB_ID
cd $L || exit 3
echo "start $(date -u +%T) $(git rev-parse --short HEAD) kernel sha $(sha256sum ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/compute_streaming.hpp | cut -c1-12)" > $O/test.log
timeout --foreground -k 10 540 python -u -m pytest -svv -p no:cacheprovider tt-project/t1511/test_lazy_ring_sdpa.py ${K:+-k "$K"} >> $O/test.log 2>&1
rc=$?; echo "end $(date -u +%T) rc=$rc" >> $O/test.log; echo $rc > $O/rc; exit $rc
