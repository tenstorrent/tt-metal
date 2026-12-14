#!/bin/bash
# t1881: plain-ssh read-only copy of two files from yyz2-d30u08 (resumable)
cd /home/smarton/fasth3/data/t1881 || exit 1
for f in dev/out/a2-s42/start-audio.npy ref-voice768-s42/forward00.pt; do
  b=$(basename $f); n=$(stat -c %s $b 2>/dev/null || echo 0)
  timeout 900 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "tail -c +$((n+1)) /mnt/raid/smarton/fasth3-t1841/$f" >> $b || exit 1
done
sha256sum start-audio.npy forward00.pt > fetched.sha256
