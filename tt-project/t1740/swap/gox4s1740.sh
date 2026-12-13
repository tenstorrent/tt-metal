#!/bin/bash
# gox4s1740.sh [stage]: on the project host. Stages the 4 s cross-decode (the swap job's kept device rows, xdec1740.py,
# jobx4s1740.sh as bin/jobx1740.sh) into /mnt/raid/smarton/fasth3-t1740/xdec4s on yyz2-c31u02, each ssh or rsync under
# `ttp lock --cpu yyz2-c31u02`, and starts it there detached (CPUS from the environment, default 40-63).
set -eu
R=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t1740/swap/xdec4s-stage
H=yyz2-c31u02; X=/mnt/raid/smarton/fasth3-t1740/xdec4s
ROWS=/home/smarton/fasth3/data/t1740/swap/out/t1740lx-served/t1740lx-served-lex4s-n107-f4-a-s44.rows.npy
[ -s $ROWS ] || { echo "gox4s1740: no $ROWS yet"; exit 3; }
rm -rf $D; mkdir -p $D/bin $D/in
cp $R/tt-project/t1740/xdec/xdec1740.py $D/bin/; cp $R/tt-project/t1740/swap/jobx4s1740.sh $D/bin/jobx1740.sh
cp $ROWS $D/in/
(cd $D && find bin in -type f | sort | xargs sha256sum > MANIFEST.sha256)
echo "gox4s1740: $(grep -c . $D/MANIFEST.sha256) files staged locally, $(du -s --block-size=1M $D | cut -f1) MB"
ttp lock --cpu $H -- timeout 250 rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=12" $D/ $H:$X/
ttp lock --cpu $H -- timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=12 $H "cd $X && sha256sum -c --quiet MANIFEST.sha256 && echo staged-ok && ls"
[ "${1:-}" = stage ] && exit 0
ttp lock --cpu $H -- ttp detach --remote $H --dir /mnt/raid/smarton/fasth3-t1740/detach xdec4s1740 -- env CPUS=${CPUS:-40-63} bash $X/bin/jobx1740.sh
