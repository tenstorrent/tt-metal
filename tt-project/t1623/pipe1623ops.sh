#!/bin/bash
# Task 1623 Step C: once a block's tensors are on f201, run the per-op replay there (host CPUs only,
# nice 19, 24 threads, started detached on f201 so a dropped ssh does not end it) and fetch out/.
set -u
ROOT=/home/smarton/fasth3/tt-metal; H=$ROOT/tt-project/t1623
R=/home/smarton/fasth3-f201/t1623; L=/home/smarton/fasth3/data/t1623/ops-out
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 f201"
END=$(( $(date +%s) + ${CAP_S:-18000} ))
late() { [ "$(date +%s)" -ge "$END" ] && { echo "gave up after ${CAP_S:-18000} s: $1"; exit 3; }; }
mkdir -p "$L"
rsync -a "$H/ops1623.py" "$H/run1623ops.sh" "f201:$R/" || exit 1
for b in ${BLOCKS:-00 24}; do
  n=$((10#$b))
  until $SSH "test -e $R/copy-b$b.done"; do late "copy of block $b"; sleep 60; done
  # stay off while a live stream holds the box
  while :; do "$ROOT/tt-project/harness/bin/ttp" occupancy f201 --step test > /dev/null 2>&1; [ $? -eq 75 ] || break; late "f201 held by a stream"; sleep 60; done
  $SSH "cd $R && mkdir -p out && rm -f out/run-b$b.rc && BLOCKS=$n setsid nohup bash -c './run1623ops.sh > out/run-b$b.log 2>&1; echo \$? > out/run-b$b.rc' > /dev/null 2>&1 < /dev/null &"
  echo "block $b replay started $(TZ=America/Toronto date +%H:%M:%S) EST"
  until $SSH "test -e $R/out/run-b$b.rc"; do late "replay of block $b"; sleep 60; done
  rsync -a "f201:$R/out/" "$L/"
  echo "block $b replay rc $(cat "$L/run-b$b.rc") $(TZ=America/Toronto date +%H:%M:%S) EST"
done
echo "pipe done"
