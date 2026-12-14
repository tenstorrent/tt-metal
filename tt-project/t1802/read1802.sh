#!/bin/bash
# t1802: run the reader (read1802.py) on the box's CPUs and pull what it wrote (rows, look grids, crops, videos).
# CPU only, no device. Use: ttp lock --cpu yyz2-d30u08 -- bash read1802.sh [--no-pairs]
set -u
R=/home/smarton/fasth3/tt-metal; C=$R/tt-project/t1802
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1802; W=$T/tree-b5fe2096ada7
D=/home/smarton/fasth3/data/ref-cells-base/out/fwd-lx
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
OPT=${1:-}
[ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { echo "the box did not answer"; exit 75; }
rsync -a --timeout=60 -e "$SSH" $C/read1802.py $BOX:$Q/ || exit 75
$SSH $BOX "mkdir -p $Q/cwd && cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
  nice -n 19 timeout 900 $T/venv/bin/python -u $Q/read1802.py $Q/out $T/t1789/out/lx-st $Q/in $W/models/tt_dit/tests/models/ltx/tools $OPT" 2>&1 | cut -c1-1200
rc=${PIPESTATUS[0]}
mkdir -p $D/read
rsync -a -z --timeout=300 --exclude look -e "$SSH" $BOX:$Q/out/read/ $D/read/ || echo "pull failed"
echo "read1802.sh rc $rc at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
exit $rc
