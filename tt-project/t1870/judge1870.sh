#!/bin/bash
# t1870: run judge1870.py on the box's CPUs (nice 19, 8 threads) from the raw frames, CPU only, no device.
# Use: ttp lock --cpu yyz2-d30u08 -- bash tt-project/t1870/judge1870.sh <steps> [x,y,w,h]
#   steps: comma list of rows,sheets,lips,open,diff (see judge1870.py). Writes $Q/clips and $Q/reads on the box.
set -u
R=/home/smarton/fasth3/tt-metal; C=$R/tt-project/t1870
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1870; TREE=tree-bd5ff4ccf50e
PICS=/mnt/raid/smarton/fasth3-t1793/in/pics; A=/home/smarton/fasth3/data/t1543/lxr-rfl
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
STEPS=${1:?steps}; CROP=${2:-}
F=$(sha256sum $A/anchor-first.png | cut -c1-64); L=$(sha256sum $A/anchor-last.png | cut -c1-64)
[ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { echo "the box did not answer"; exit 75; }
$SSH $BOX "mkdir -p $Q/bin $Q/home $Q/clips $Q/reads" || exit 75
rsync -a --timeout=60 -e "$SSH" $C/judge1870.py $BOX:$Q/bin/ || exit 75
[ ! -s $C/spans1870.json ] || rsync -a --timeout=60 -e "$SSH" $C/spans1870.json $BOX:$Q/reads/ || exit 75
$SSH $BOX "cd $Q && env -i PATH=$T/venv/bin:/usr/bin:/bin HOME=$Q/home LANG=C.UTF-8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 T1870_SEED=${T1870_SEED:-42} T1870_ARMS=${T1870_ARMS:-} \
  nice -n 19 timeout 255 $T/venv/bin/python -u $Q/bin/judge1870.py $STEPS $T/$TREE $Q/out $PICS $Q/clips $Q/reads $F $L $CROP" 2>&1 | grep -v ' INFO ' | cut -c1-700
rc=${PIPESTATUS[0]}
echo "judge1870.sh $STEPS rc $rc at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
exit $rc
