#!/bin/bash
# ramplut.sh: line C7 of the pixel-ramp cell, the float form against the table form on the four clips (form pr).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
X=/home/smarton/fasth3/private/erosmax-colour/t1482; P9=/home/smarton/fasth3/private/erosmax-colour/t1449
O9=/home/smarton/fasth3/data/t1449/out/v1th; C=$X/ramp; H=v1th-ex4s-10-f8-2p-s; PAN=v1th-ex2s-10-f8-2p-s44
for r in 1 2; do
  for s in 44 42 43; do $PY -I $D/ramplut1482.py $P9/clips/$H$s.mp4 $O9/$H$s.json $C/$H$s.json; done
  $PY -I $D/ramplut1482.py $P9/motion/clips/$PAN.mp4 $O9/$PAN.json $C/$PAN.json
done
echo "RAMPLUT DONE"
