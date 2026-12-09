#!/bin/bash
# Task 1623 Step C: copy the inputs of the per-op replay from blx04 to f201 (host CPUs only there).
# Per block: x, n1, k, v, kn whole; q, qn, att, ares, gate as every 8th packed row (cut here, one process).
# Marks each block on f201 with copy-bNN.done. BLOCKS="00 24" by default.
set -u
ROOT=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t1623/dev/flashorefpops/blocks
ST=/home/smarton/fasth3/data/t1623/ops-stage
R=/home/smarton/fasth3-f201/t1623
BLOCKS="${BLOCKS:-00 24}"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
rs() { nice -n 19 ionice -c3 rsync -a --partial --inplace -e "$SSH" "$@"; }
mkdir -p "$ST"
first=1
for b in $BLOCKS; do
  pids=()
  for t in x n1 k v kn; do rs "$D/block$b-$t.pt" "f201:$R/dev/" & pids+=($!); done
  if [ $first = 1 ]; then
    first=0
    ( rs "$D/entry.pt" "$D/meta.json" "$D/rope-cos.pt" "$D/rope-sin.pt" "f201:$R/dev/" \
      && rs "$ROOT/tt-project/t1577/cmp1577.py" "f201:$R/" \
      && rs /home/smarton/fasth3/data/t1577/f32-f0/blocks/layout.pt /home/smarton/fasth3/data/t1577/f32-f0/blocks/blocks.json "f201:$R/cpu/" \
      && rs /home/smarton/fasth3/data/t1577/f32-f0/forward00.pt "f201:$R/cpu/forward00-f32.pt" \
      && rs /home/smarton/fasth3/data/t1517/bf16-f0/forward00.pt "f201:$R/cpu/forward00-bf16-t1517.pt" ) & pids+=($!)
  fi
  "$ROOT/tt-project/harness/bin/fasth3-cpu" "$ROOT/python_env/bin/python" "$ROOT/tt-project/t1623/subset1623.py" "$D" "$ST" "$b" || { echo "subset $b failed"; exit 1; }
  rs "$ST"/block$b-*-s8.pt "f201:$R/dev/" & pids+=($!)
  bad=0
  for p in "${pids[@]}"; do wait "$p" || bad=1; done
  [ $bad = 0 ] || { echo "copy of block $b failed"; exit 1; }
  $SSH f201 "touch $R/copy-b$b.done && ls $R/dev | wc -l" || exit 1
  echo "block $b copied $(TZ=America/Toronto date +%H:%M:%S) EST"
done
echo "copy done"
