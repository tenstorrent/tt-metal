#!/bin/bash
# t1870 decode split: pack the box-side borders of each arm into one small file on the box (float16 device RGB frames,
# the Y planes, the still mask as bits; nice 19, one thread, under $Q/dsplit only) and bring it to the packet folder.
# Old use line removed 03:52 PST 12-14: this script pulled from yyz2-d30u08 under its cpu lock; never wait on that lock (restart rule of run 7330). The decode rows come through mkrows1870.sh from yyz2-d26u08, no box lock.
set -u
R=/home/smarton/fasth3/tt-metal
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1870
D=/home/smarton/fasth3/data/flash-fl-voice-packet/decode-split
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
for arm in "$@"; do
  # packed once: a second run only resumes the copy (the zip would differ and restart it)
  $SSH $BOX "cd $Q/dsplit/$arm && [ -s SMALL.sha256 ] && ls -la small.npz | cut -c20-60" || \
  $SSH $BOX "cd $Q/dsplit/$arm && env -i PATH=$T/venv/bin:/usr/bin:/bin HOME=$Q/dsplit/home LANG=C.UTF-8 OMP_NUM_THREADS=1 nice -n 19 timeout 120 \
    $T/venv/bin/python -c \"
import numpy as np
F = (0, 8, 24, 120)
dev = np.stack([np.load('dev-raw-f%03d.npy' % f) for f in F]).astype(np.float16)
np.savez_compressed('small.npz', frames=np.array(F), dev_raw_f16=dev, yuv_y=np.load('yuv-y.npy'), mp4_y=np.load('mp4-y.npy'),
                    mask_bits=np.packbits(np.load('still-mask.npy')), mask_shape=np.array(np.load('still-mask.npy').shape))
\" && sha256sum small.npz box.json > SMALL.sha256 && ls -la small.npz | cut -c20-60" || exit 75
  mkdir -p $D/box/$arm
  $R/tt-project/harness/bin/ttp copy -- rsync -a --partial $BOX:$Q/dsplit/$arm/small.npz $BOX:$Q/dsplit/$arm/box.json \
    $BOX:$Q/dsplit/$arm/SMALL.sha256 $D/box/$arm/ || exit 75
  (cd $D/box/$arm && sha256sum -c SMALL.sha256) || exit 3
done
