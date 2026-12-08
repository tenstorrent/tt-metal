#!/bin/bash
# look-ramp.sh: difference pictures of cell pixel-ramp (forms pr, pf against a0) for the look before the numbers.
D=$(cd "$(dirname "$0")" && pwd); PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
X=/home/smarton/fasth3/private/erosmax-colour/t1482; mkdir -p $X/look
for n in v1th-ex4s-10-f8-2p-s44 v1th-ex4s-10-f8-2p-s42 v1th-ex4s-10-f8-2p-s43 v1th-ex2s-10-f8-2p-s44; do
  for f in pr pf; do $PY -I $D/look1482.py $X/clips/$n-a0.mp4 $X/clips/$n-$f.mp4 $X/look/$n-$f 2 8 24 120; done
done
echo "LOOK RAMP DONE"
