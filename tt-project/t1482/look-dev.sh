#!/bin/bash
# look-dev.sh: difference pictures of blx04 job 994's clips (lever B arms against as served; fast pan ec against 2e).
D=$(cd "$(dirname "$0")" && pwd); PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
X=/home/smarton/fasth3/private/erosmax-colour/t1482; P9=/home/smarton/fasth3/private/erosmax-colour/t1449; mkdir -p $X/look
B=v1th-ex4s-10-f8
for p in 2r-s44 r3-s44 r4-s44 2r-s42 2r-s43 r3-s42; do
  $PY -I $D/look1482.py $P9/clips/$B-2p-${p#*-}.mp4 $X/clips/$B-$p.mp4 $X/look/$B-$p 2 8 24 120
done
FP=v1th-ex2fl-10-f3r1
$PY -I $D/look1482.py $X/clips/$FP-2e-s44.mp4 $X/clips/$FP-ec-s44.mp4 $X/look/$FP-ec-s44 2 8 24 48 120 240
echo "LOOK DEV DONE"
