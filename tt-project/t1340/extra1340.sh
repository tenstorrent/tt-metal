#!/bin/bash
# FastH3 task #1340: the extra enc-still test (plan: EXTRA-ENC-STILL.txt beside the rule file), text then
# leaves, each with its wobble1320.py read. CPU only, through fasth3-cpu (waits its turn behind chain1340).
set -u
R=/home/smarton/fasth3/tt-metal
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
CPU=$R/tt-project/harness/bin/fasth3-cpu
P=/home/smarton/fasth3/private/erosmax-wobble-pulse
O=/home/smarton/fasth3/data/t1340
export HF_HUB_OFFLINE=1
for n in ${NAMES:-text leaves}; do
  "$CPU" "$PY" -I -B "$R/tt-project/t1340/encstill1340.py" "$n" || { echo "enc-still $n failed"; exit 1; }
  [ -e "$P/rows-enc-still-$n.json" ] || "$CPU" env WOBBLE_SCALE=y "$PY" -I -B "$R/tt-project/t1320/wobble1320.py" \
    read "$P/rows-enc-still-$n.json" "enc-still-$n=$O/enc-still-$n.yuv" || { echo "read $n failed"; exit 1; }
  echo "STAGE-DONE enc-still-$n $(date +%H:%M:%S)"
done
echo EXTRA-DONE
