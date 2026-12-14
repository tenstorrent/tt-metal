#!/bin/bash
# t1818: side-by-side clips (arm a of task 1810 | arm e | arm w, per seed) made on the box's CPUs from the raw frames,
# then pulled and copied beside the private table. CPU only, no device. The box goes to Quad at 20:40 PST 12-13, so it
# starts only until 20:28 PST. Use: ttp lock --cpu yyz2-d30u08 -- bash pair1818.sh
set -u
R=/home/smarton/fasth3/tt-metal; C=$R/tt-project/t1818/scratch
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1818
D=/home/smarton/fasth3/data/ref-cells-base/out/carry-lx
P=/home/smarton/fasth3/private/fl2v-ref/cells-base
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
[ "$(date +%s)" -le 1797222480 ] || { echo "pair1818: after 20:28 PST, not started"; exit 9; }
[ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { echo "the box did not answer"; exit 75; }
$SSH $BOX "[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] && awk '{exit !(\$1 < 40)}' /proc/loadavg" || { echo "HOLD file or host load 40 or more: not started"; exit 75; }
rsync -a --timeout=60 -e "$SSH" $C/pair1818.py $BOX:$Q/ || exit 75
$SSH $BOX "mkdir -p $Q/cwd && cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  nice -n 19 timeout 240 $T/venv/bin/python -u $Q/pair1818.py $Q/out $T/t1810/out" 2>&1 | cut -c1-600
rc=${PIPESTATUS[0]}
mkdir -p $D/read
if rsync -a --timeout=200 -e "$SSH" $BOX:$Q/out/read/carry-lx-s4[234].mp4 $D/read/; then
  [ "$rc" = 0 ] && cp -p $D/read/carry-lx-s4[234].mp4 $P/
else echo "pull failed"; fi
echo "pair1818.sh rc $rc at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
exit $rc
