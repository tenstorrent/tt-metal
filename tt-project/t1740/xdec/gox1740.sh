#!/bin/bash
# gox1740.sh: on the project host. Stages the cross-decode's files (28 MB: the device clip's kept rows, xdec1740.py,
# jobx1740.sh) into /mnt/raid/smarton/fasth3-t1740/xdec on yyz2-c31u02, each ssh or rsync under
# `ttp lock --cpu yyz2-c31u02`, and starts jobx1740.sh there detached. `gox1740.sh stage` stages only.
set -eu
R=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t1740/xdec/stage
H=yyz2-c31u02; X=/mnt/raid/smarton/fasth3-t1740/xdec
ROWS=/home/smarton/fasth3/data/t1419/out/lxs/lxs-ex4s-n243-f4-a-s44.rows.npy
rm -rf $D; mkdir -p $D/bin $D/in
cp $R/tt-project/t1740/xdec/xdec1740.py $R/tt-project/t1740/xdec/jobx1740.sh $D/bin/
cp $ROWS $D/in/
(cd $D && find bin in -type f | sort | xargs sha256sum > MANIFEST.sha256)
echo "gox1740: $(grep -c . $D/MANIFEST.sha256) files staged locally, $(du -s --block-size=1M $D | cut -f1) MB"
ttp lock --cpu $H -- timeout 250 rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=12" $D/ $H:$X/
ttp lock --cpu $H -- timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=12 $H "cd $X && sha256sum -c --quiet MANIFEST.sha256 && echo staged-ok && ls"
[ "${1:-}" = stage ] && exit 0
ttp lock --cpu $H -- ttp detach --remote $H --dir /mnt/raid/smarton/fasth3-t1740/detach xdec1740 -- bash $X/bin/jobx1740.sh
