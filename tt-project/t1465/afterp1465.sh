#!/bin/bash
# afterp1465.sh <chain name> <label>: waits for the chain's exit file (t1465/<chain>.done), then runs the CPU post
# (post1465.sh <label>) when the job left at least one clip, and writes t1465/post-<chain>.done "<chain rc> <post rc or
# none>" in every case. Started detached; it holds no device and no CPU while it waits (post1465.sh takes fasth3-cpu
# per command itself).
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1465
N=${1:?chain name}; LABEL=${2:?label}; OUT=$D/post-$N.done
n=0
while [ ! -s "$D/$N.done" ]; do
  n=$((n + 1))
  if [ $n -gt 1440 ]; then echo "none timeout" > "$OUT.tmp"; mv -f "$OUT.tmp" "$OUT"; exit 3; fi
  sleep 30
done
rc=$(cat "$D/$N.done"); prc=none
if ls /home/smarton/fasth3/data/t1465/out/$LABEL/*.mp4 > /dev/null 2>&1; then
  bash $D/post1465.sh $LABEL < /dev/null; prc=$?
fi
echo "$rc $prc" > "$OUT.tmp"; mv -f "$OUT.tmp" "$OUT"
