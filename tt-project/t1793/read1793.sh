#!/bin/bash
# t1793: run the reader (read1793.py) on the box's CPUs for one cell and pull what it wrote (rows, look grids, strips,
# pairs). CPU only, no device. Use: ttp lock --cpu yyz2-d30u08 -- bash read1793.sh <voice|pics> [--no-pairs]
set -u
R=/home/smarton/fasth3/tt-metal; C=$R/tt-project/t1793
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=/mnt/raid/smarton/fasth3-t1793; W=$T/tree-b5fe2096ada7
D=/home/smarton/fasth3/data/flash-ref-weights
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
TAG=${1:?tag}; OPT=${2:-}
case $TAG in voice | pics) ;; *) echo "tag voice|pics"; exit 2 ;; esac
[ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { echo "the box did not answer"; exit 75; }
rsync -a --timeout=60 -e "$SSH" $C/read1793.py $BOX:$Q/bin/ || exit 75
$SSH $BOX "cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/bin:/bin HOME=$Q/home LANG=C.UTF-8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
  nice -n 19 timeout 800 $T/venv/bin/python -u $Q/bin/read1793.py $Q/out/$TAG $Q/in/$TAG $W/models/tt_dit/tests/models/ltx/tools $TAG $OPT" 2>&1 | cut -c1-1200
rc=${PIPESTATUS[0]}
mkdir -p $D/out/$TAG/read
rsync -a -z --timeout=300 -e "$SSH" $BOX:$Q/out/$TAG/read/ $D/out/$TAG/read/ || echo "pull failed"
echo "read1793.sh $TAG rc $rc at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
exit $rc
