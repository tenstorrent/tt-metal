#!/bin/bash
# t1870: write the raw clips of seed 42 as mp4 with the tree's own exporter on the box's CPUs (nice 19, 8 threads), the look grids of each
# pair, and sha256 of the decode-split files. CPU only, no device.
# Use: ttp lock --cpu yyz2-d30u08 -- bash tt-project/t1870/exp1870.sh <base>:<arm> ...
set -u
R=/home/smarton/fasth3/tt-metal
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1870; TREE=tree-bd5ff4ccf50e
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
[ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { echo "the box did not answer"; exit 75; }
rsync -a --timeout=60 -e "$SSH" $R/tt-project/t1870/exp1870.py $BOX:$Q/bin/ || exit 75
$SSH $BOX "mkdir -p $Q/home $Q/clips && cd $Q && env -i PATH=$T/venv/bin:/usr/bin:/bin HOME=$Q/home LANG=C.UTF-8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 T1870_SEED=${T1870_SEED:-42} \
  nice -n 19 timeout ${T1870_EXP_TIMEOUT:-500} $T/venv/bin/python -u $Q/bin/exp1870.py $T/$TREE $Q/out $Q/clips $* && cd $Q && nice -n 19 sha256sum clips/*.mp4" 2>&1 | cut -c1-400
exit ${PIPESTATUS[0]}
