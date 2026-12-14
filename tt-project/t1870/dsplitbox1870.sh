#!/bin/bash
# t1870 decode split: the device-side borders (device float RGB, raw YUV, MP4) of the saved clips at frames 0, 8, 24, 120,
# read on the box's CPUs (nice 19, 8 threads, light reads), written under $Q/dsplit only. CPU only, no device.
# Use: timeout 290 ttp lock --cpu yyz2-d30u08 -- timeout 270 bash tt-project/t1870/dsplitbox1870.sh <arm> ...
set -u
R=/home/smarton/fasth3/tt-metal
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1870; TREE=tree-bd5ff4ccf50e
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
[ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { echo "the box did not answer"; exit 75; }
$SSH $BOX "mkdir -p $Q/dsplit/bin $Q/dsplit/home" || exit 75
rsync -a --timeout=60 -e "$SSH" $R/tt-project/t1870/dsplitbox1870.py $BOX:$Q/dsplit/bin/ || exit 75
$SSH $BOX "cd $Q/dsplit && env -i PATH=$T/venv/bin:/usr/bin:/bin HOME=$Q/dsplit/home LANG=C.UTF-8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
  MKL_NUM_THREADS=8 nice -n 19 timeout 240 $T/venv/bin/python -u $Q/dsplit/bin/dsplitbox1870.py $T/$TREE $Q $Q/dsplit $* \
  && nice -n 19 sha256sum */*.npy */box.json > $Q/dsplit/BOX.sha256 && wc -l < $Q/dsplit/BOX.sha256" 2>&1 | cut -c1-1500
exit ${PIPESTATUS[0]}
