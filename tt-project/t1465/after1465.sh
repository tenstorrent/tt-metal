#!/bin/bash
# after1465.sh [<chain name> [<label>]]: waits for the chain's exit file (t1465/<chain>.done), then runs the CPU post
# of the served tracking shots (post1465.sh <label>) when the job left at least one clip, and writes
# t1465/post-served.done "<chain rc> <post rc or none>" in every case. Started detached; it holds no device and no
# CPU while it waits (post1465.sh takes fasth3-cpu per command itself).
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1465
N=${1:-pan1}; LABEL=${2:-hffm4}; OUT=$D/post-served.done
n=0
while [ ! -s "$D/$N.done" ]; do
  n=$((n + 1))
  if [ $n -gt 1440 ]; then echo "none timeout" > "$OUT.tmp"; mv -f "$OUT.tmp" "$OUT"; exit 3; fi
  sleep 30
done
c=$(cat "$D/$N.done"); p=none
if ls /home/smarton/fasth3/data/t1465/out/$LABEL/*.json > /dev/null 2>&1; then
  bash "$D/post1465.sh" "$LABEL"; p=$?
fi
echo "$c $p" > "$OUT.tmp"; mv -f "$OUT.tmp" "$OUT"
echo "after1465: chain $N exit $c, post $p"
[ "$c" = 0 ] && [ "$p" = 0 ]
