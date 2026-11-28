#!/bin/bash
# mkpack912.sh: t912's kernel pack = t891's pack with marks912.diff (the K/Q wait split, branch commit f2be34a1661)
# on every marked arm. The archive keeps t891's name: exa891.sh reads kern891.tgz.
set -e
T=$(dirname "$(readlink -f "$0")"); S=/home/smarton/fasth3/data/t891/pack; D=/home/smarton/fasth3/data/t912
mkdir -p $D; rm -rf "${D:?}/pack"; cp -r $S $D/pack
for a in rtprofb rtprofb2 mprofb; do patch -s --no-backup-if-mismatch -p9 -d $D/pack/$a/sdpa < $T/marks912.diff; done
tar czf $D/kern891.tgz -C $D/pack .
