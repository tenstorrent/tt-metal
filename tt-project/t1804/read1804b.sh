#!/bin/bash
# t1804: run the added read (read1804b.py, luma percentiles) on the box's CPUs and pull spread.json / spread.md.
# CPU only, no device. Use: ttp lock --cpu yyz2-d30u08 -- bash read1804b.sh
set -u
R=/home/smarton/fasth3/tt-metal; C=$R/tt-project/t1804
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1804
D=/home/smarton/fasth3/data/ref-cells-base/out/noanchor-lx
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
[ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { echo "the box did not answer"; exit 75; }
rsync -a --timeout=60 -e "$SSH" $C/read1804b.py $BOX:$Q/read1804b.py.new || exit 75
$SSH $BOX "mv $Q/read1804b.py.new $Q/read1804b.py && cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  nice -n 19 timeout 240 $T/venv/bin/python -u $Q/read1804b.py $Q/out $T/t1789/out/lx-st" 2>&1 | cut -c1-1200
rc=${PIPESTATUS[0]}
rsync -a -z --timeout=120 -e "$SSH" $BOX:$Q/out/read/spread.json $BOX:$Q/out/read/spread.md $D/read/ || echo "pull failed"
echo "read1804b.sh rc $rc at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
exit $rc
