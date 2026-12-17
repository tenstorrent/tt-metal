#!/bin/bash
# task 2065: the host-side steps that follow the chain's device jobs, model-free (started detached, --idle-ok):
# waits for the first + last pair, runs its measures, background rows and side-by-side clips (post2065.sh se),
# then waits for the chain's end and writes the single-clip and 10 at once rows to files. Marker: $Q/after.done
set -u
Q=/home/smarton/fasth3/data/t2065; S=$(cd "$(dirname "$0")" && pwd)
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
until [ -e $Q/out/complete-se ] || [ -e $Q/out/failed-se ] || [ -e $Q/chain.done ]; do sleep 30; done
if [ -e $Q/out/complete-se ]; then
  $PY $S/rows2065.py se > $Q/out/rows-se.txt 2>&1
  bash $S/post2065.sh se
  $PY $S/bgrows2065.py se > $Q/out/bgrows-se.txt 2>&1
fi
until [ -e $Q/chain.done ]; do sleep 30; done
for p in bt be; do
  [ -e $Q/out/complete-$p ] && echo "$p: $(cat $Q/out/complete-$p)" || echo "$p: not complete ($(cat $Q/out/failed-$p 2>/dev/null | head -c 200))"
done > $Q/out/b10state.txt
$PY $S/b10rows2065.py > $Q/out/b10rows.txt 2>&1
$PY $S/b10rows2065.py --json > $Q/out/b10rows.json 2>$Q/out/b10rows.err
touch $Q/after.done
echo "after2065: done $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
