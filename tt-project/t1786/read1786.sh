#!/bin/bash
# t1786: run the reader (read1786.py) on the box's CPUs for one cell and pull what it wrote (rows, grids, pairs).
# CPU only, no device. Use: ttp lock --cpu yyz2-d30u08 -- bash read1786.sh <pictures|video>
set -u
R=/home/smarton/fasth3/tt-metal; C=$R/tt-project/t1786
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1786; W=$T/tree-b5fe2096ada7
D=/home/smarton/fasth3/data/ref-cells-erosmax
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
CELL=${1:?cell}
case $CELL in pictures | video) ;; *) echo "cell pictures|video"; exit 2 ;; esac
[ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { echo "the box did not answer"; exit 75; }
rsync -a --timeout=60 -e "$SSH" $C/read1786.py $BOX:$Q/ || exit 75
$SSH $BOX "cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
  nice -n 19 timeout 900 $T/venv/bin/python -u $Q/read1786.py $Q/out/$CELL $Q/in $W/models/tt_dit/tests/models/ltx/tools" 2>&1 | cut -c1-1000
rc=${PIPESTATUS[0]}
mkdir -p $D/out/$CELL/read
rsync -a -z --timeout=300 -e "$SSH" $BOX:$Q/out/$CELL/read/ $D/out/$CELL/read/ || echo "pull failed"
echo "read1786.sh $CELL rc $rc at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
exit $rc
