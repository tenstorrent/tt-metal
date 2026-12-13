#!/bin/bash
# t1789: run the reader (read1789.py) on the box's CPUs for one tag and pull what it wrote (rows, look grids, strips,
# pairs). CPU only, no device. Use: ttp lock --cpu yyz2-d30u08 -- bash read1789.sh <em-fl|lx-fl|hf-fl|lx-st> [--no-pairs]
set -u
R=/home/smarton/fasth3/tt-metal; C=$R/tt-project/t1789
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1789; W=$T/tree-b5fe2096ada7
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
TAG=${1:?tag}; OPT=${2:-}
case $TAG in em-fl) D=/home/smarton/fasth3/data/ref-cells-erosmax ;; lx-fl | hf-fl | lx-st) D=/home/smarton/fasth3/data/ref-cells-base ;;
  *) echo "tag em-fl|lx-fl|hf-fl|lx-st"; exit 2 ;; esac
[ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { echo "the box did not answer"; exit 75; }
rsync -a --timeout=60 -e "$SSH" $C/read1789.py $BOX:$Q/ || exit 75
$SSH $BOX "cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
  nice -n 19 timeout 800 $T/venv/bin/python -u $Q/read1789.py $Q/out/$TAG $Q/in $W/models/tt_dit/tests/models/ltx/tools $TAG $OPT" 2>&1 | cut -c1-1200
rc=${PIPESTATUS[0]}
mkdir -p $D/out/novel-$TAG/read
rsync -a -z --timeout=300 -e "$SSH" $BOX:$Q/out/$TAG/read/ $D/out/novel-$TAG/read/ || echo "pull failed"
echo "read1789.sh $TAG rc $rc at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
exit $rc
