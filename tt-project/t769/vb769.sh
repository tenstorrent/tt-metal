#!/bin/bash
# t769: VBench (CPU only, niced) by #707's method over a list of saved clips, in ONE process that scores them one
# after another (tt-project/t769/vb769.py, 2 torch threads). Why one: the scoring cap on blx04 (user msg 1108, at most
# 4 FastH3 scoring processes at once, a task's clips one after another); harness/bin/fasth3-vbcap may pause it
# behind older ones: a paused process is not hung, never kill, continue or time it out by hand.
# It uses #707's VBench venv and weight cache (data/t707) and writes <tag>.log to data/t769/vb.
# Usage: vb769.sh <list file of "<mp4> <arm>_<mode>_<case>_s<seed>" lines> [rows file]
#   then vbsum769.py data/t769/vb <base arm> <arm>... prints each arm against the base arm.
set -o pipefail
P=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t769; R7=/home/smarton/fasth3/data/t707
O=$R/vb; N=2
export VBENCH_CACHE_DIR=$R7/vbench_cache TORCH_HOME=$R7/vbench_cache/torch_hub HF_HOME=$R7/vbench_cache/hf XDG_CACHE_HOME=$R7/vbench_cache/xdg
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$N MKL_NUM_THREADS=$N T769_VB_THREADS=$N PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp TZ=America/Los_Angeles
[ $# -ge 1 ] && [ -s "$1" ] || { echo "usage: vb769.sh <list file> [rows file]"; exit 2; }
mkdir -p $O $R/tmp; cd $R
# one instance at a time: a second one would be a second scoring process of this task
exec 9> $O/.lock; flock -n 9 || { echo "[vb769] another vb769.sh is scoring: add lines to its list instead"; exit 3; }
# through fasth3-score: it takes one of the 4 scoring places on blx04 (2 threads, nice 19, CPUs 24-31)
$P/tt-project/harness/bin/fasth3-score --py $P/tt-project/t769/vb769.py "$1" $O ${2:+"$2"} 9>&-
