#!/bin/bash
# forcechain1161.sh
# After the device chain bk (chain1161.sh bk lx.d c4-s42-blk: forward 1 with every block's rows read back) has ended:
# the authors' fp32 blocks on the device's block inputs (cpurun1161.sh force), then the split table with the forced
# arms in split-force.txt and split-force.json. A CPU run refused for host memory (exit 75) is tried again every
# 10 min, 6 times. Launch: ttp detach fc --step none --idle-ok "waits on the blx04 broker job, then one CPU run" ...
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1161
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
B=$R/out/lx.d/lx.d-c4-s42-blk.blocks
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
while [ ! -e $T/t1161/bk.done ]; do sleep 60; done
n=$(ls $B/*.pt 2>/dev/null | wc -l)
echo "forcechain1161 $(now): chain bk ended with rc $(cat $T/t1161/bk.done); $n block dumps in $B"
[ "$n" -eq 74 ] || { echo "forcechain1161: 74 dumps are needed: the CPU run is not started"; exit 3; }
$T/harness/bin/ttp progress report result --key bk-dumps "$n block dumps of forward 1 in $B" || true
rc=0
for try in 1 2 3 4 5 6; do
  bash $T/t1161/cpurun1161.sh force; rc=$?
  [ $rc -eq 75 ] || break
  sleep 600
done
echo "forcechain1161 $(now): cpurun1161.sh force rc $rc"
[ -e $R/cpu-force/forward00.pt ] || exit 4
$T/harness/bin/ttp progress report result --key cpu-force "$R/cpu-force/force.json and forward00.pt on disk" || true
cd $R/work || exit 2
HF_HUB_OFFLINE=1 $T/harness/bin/fasth3-cpu $PY -I $T/t1161/split1161.py $R/split-force.json > $R/split-force.txt 2>&1; rc=$?
echo "forcechain1161 $(now): split rc $rc: $R/split-force.txt"
exit $rc
