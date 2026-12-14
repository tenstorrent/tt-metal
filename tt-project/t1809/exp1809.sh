#!/bin/bash
# t1809: write the raw clips of the floor-line pairs as mp4 on the box's CPUs (nice 19, 8 threads) and pull them with
# the look grids and the start and last pictures. CPU only, no device.
# Use: ttp lock --cpu yyz2-d30u08 -- bash exp1809.sh [<tree> <as served>:<arm> ...]
set -u
R=/home/smarton/fasth3/tt-metal; C=$R/tt-project/t1809
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1809; IN=/mnt/raid/smarton/fasth3-t1793/in
D=/home/smarton/fasth3/data/flash-ref-overhead
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
TREE=${1:-tree-13e7d49f9579}; shift || true
PAIRS=${*:-c:d cs:ds}
[ "$(TZ=America/Los_Angeles date +%s)" -lt 1797223200 ] || { echo "exp1809: past 20:40 PST, the box is no longer ours"; exit 3; }
[ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { echo "the box did not answer"; exit 75; }
rsync -a --timeout=60 -e "$SSH" $C/exp1809.py $BOX:$Q/bin/ || exit 75
$SSH $BOX "mkdir -p $Q/home $Q/clips/$TREE && cd $Q && env -i PATH=$T/venv/bin:/usr/bin:/bin HOME=$Q/home LANG=C.UTF-8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
  nice -n 19 timeout 800 $T/venv/bin/python -u $Q/bin/exp1809.py $T/$TREE $Q/out/$TREE $Q/clips/$TREE $PAIRS" 2>&1 | cut -c1-600
rc=${PIPESTATUS[0]}
mkdir -p $D/clips/$TREE $D/in/voice $D/in/pics
rsync -a --timeout=600 -e "$SSH" --exclude '*.tmp.mp4' $BOX:$Q/clips/$TREE/ $D/clips/$TREE/ || { echo "pull failed"; rc=75; }
for J in voice pics; do rsync -a --timeout=120 -e "$SSH" $BOX:$IN/$J/first.png $BOX:$IN/$J/last.png $D/in/$J/ || echo "pictures of $J not pulled"; done
echo "exp1809.sh $TREE rc $rc at $(TZ=America/Los_Angeles date +%H:%M:%S) PST: $(ls $D/clips/$TREE/*.mp4 2> /dev/null | wc -l) clips"
exit $rc
