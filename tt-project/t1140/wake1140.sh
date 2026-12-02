#!/bin/bash
# wake1140.sh: the worker's wake check of task #1140 after its first hand-off (read-only, model-free).
# Exit 0 when there is something to read: the first job (139, chain s3dw) did not end as planned; or the alley chain
# (s3da) failed; or it ended and the hedgehog chain (s3de) ended too or it is past 04:50 PST 12-02. Else exit 1.
D=/home/smarton/fasth3/tt-metal/tt-project/t1140
if [ -e $D/s3dw.done ] && ! grep -qxE '0|16' $D/s3dw.done; then echo "s3dw ended $(cat $D/s3dw.done): the first job did not end as planned"; exit 0; fi
if [ -e $D/s3da.done ]; then
  grep -qx 0 $D/s3da.done || { echo "s3da ended $(cat $D/s3da.done): the alley chain failed"; exit 0; }
  [ ! -e $D/s3de.done ] || { echo "s3da and s3de ended: the first two clips"; exit 0; }
  [ "$(date +%s)" -lt 1796215800 ] || { echo "s3da ended, past 04:50 PST: the alley clip"; exit 0; }
fi
echo "waits on blx04 jobs 139, 140 and 142 (chains s3dw, s3da, s3de)"; exit 1
