#!/bin/bash
# blocktest6367.sh SCENE SEED TAG LOOP_THREADS (env CPUS): on a render box, detached. The test the coordinator ordered
# on 2026-12-15 15:55 PST after ltx-rt-mac's note facac4c1c6baf89c: from one saved state of an ex2 render (its
# forward00.pt, staged in test6367/in-SCENE-sSEED/) compute the next block (block 1 of forward 2) with the render's own
# command line (job1895a.sh: 15 threads up to the loop's first input, LOOP_THREADS from there, 0 = 15 throughout), in a
# test folder of its own, never in the render's folder. It ends its own python child right after that block's state is
# saved, keeps the state's hashes (tensor and file sha256, from run.log) in RESULT and removes the 1.67 GB state.
# A test, not a render: it writes no clip and no forward. No chip access, no token.
set -uo pipefail
T=$(cd "$(dirname "$0")/.." && pwd); S=$1; K=$2; TAG=$3; LOOP=$4; THREADS=15
export PATH=/usr/local/bin:/usr/bin:/bin
say() { echo "[blocktest6367 $S s$K $TAG $(date -u +%FT%TZ)] $*"; }
case $T in /mnt/raid/smarton/fasth3-t1895) ;; *) say "STOP: this is $T, not the task's folder"; exit 3 ;; esac
case $S-$K in ex2-45|ex2-46) ;; *) say "STOP: $S $K is not an ex2 case"; exit 2 ;; esac
[ -n "${CPUS:-}" ] || { say "STOP: CPUS is not set"; exit 2; }
. $T/box.env
IN=$T/test6367/in-$S-s$K; OUT=$T/test6367/$S-s$K-$TAG; F=blockstate-f2-b01.pt
[ -e $OUT/RESULT ] && { cat $OUT/RESULT; exit 0; }
[ -s $IN/forward00.pt ] || { say "STOP: no $IN/forward00.pt"; exit 3; }
(cd $T && sha256sum -c --quiet SEED-$S.sha256 && cd noise-s$K && sha256sum -c --quiet ../noise-s$K.sha256) || { say "STOP: text state or noise not whole"; exit 3; }
avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
[ "$avail" -ge 200 ] || { say "STOP: only ${avail} GB of memory available"; exit 6; }
rm -rf $OUT; mkdir -p $OUT $T/run; ln $IN/forward00.pt $OUT/forward00.pt; cp $T/seed/$S/text-state.* $OUT/; cd $T/run
fin=$(sha256sum $OUT/forward00.pt | cut -d' ' -f1)
say "start: CPUs $CPUS, $THREADS threads (loop $LOOP, 0 = the same), forward00.pt sha256 $fin, load $(cut -d' ' -f1-3 /proc/loadavg), ${avail} GB available"
nice -n 19 taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
  HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  $VENV/bin/python -I -B $T/bin/ref1517.py flash --steps 6 --out $OUT \
  --prompt-file $T/in/$S-prompt.txt --image $T/in/$S-first.png --last-image $T/in/$S-last.png \
  --seed $K --height 768 --width 1344 --num-frames 243 --lift-min-duration \
  --hyperflow-src $SRC --model $T/model --weights $T/weights \
  --threads $THREADS --loop-threads $LOOP --noise-dir $T/noise-s$K --transformer-dtype float32 --block-progress 4 --block-state 1 --yield-cmd "cat $T/stop" > $OUT/py.log 2>&1 &
P=$!; t0=$(date +%s); why=""
while kill -0 $P 2>/dev/null; do
  [ -s $OUT/$F.sha256 ] && break
  { grep -qE 'forward 1: block |forward00.pt.*not used' $OUT/run.log 2>/dev/null || grep -q Traceback $OUT/py.log 2>/dev/null; } && { why="the saved forward was not read back (or an error)"; break; }
  [ $(($(date +%s) - t0)) -gt 2400 ] && { why="no block state within 40 min"; break; }
  sleep 3
done
kill -0 $P 2>/dev/null || [ -s $OUT/$F.sha256 ] || why=${why:-"python ended by itself (rc $(wait $P; echo $?))"}
kill -TERM $P 2>/dev/null; for i in $(seq 20); do kill -0 $P 2>/dev/null || break; sleep 2; done; kill -KILL $P 2>/dev/null; wait $P 2>/dev/null
line=$(grep -E "state saved as $F" $OUT/run.log 2>/dev/null | tail -1)
tens=$(sed -n 's/.*tensor sha256 \([0-9a-f]\{64\}\).*/\1/p' <<< "$line"); file=$(sed -n 's/.*file sha256 \([0-9a-f]\{64\}\).*/\1/p' <<< "$line")
back=$(grep -c 'forward 1: read back from forward00.pt' $OUT/run.log 2>/dev/null); thr=$(grep -E 'threads: ' $OUT/run.log 2>/dev/null | tail -1 | sed 's/.*threads: //')
rm -f $OUT/blockstate-f?-b??.pt $OUT/blockstate-*.tmp
if [ -n "$tens" ] && [ "$back" = 1 ] && [ -z "$why" ]; then
  echo "OK $S-s$K $TAG host=$(hostname -s) cpus=$CPUS threads=$THREADS loop=$LOOP (${thr:-15 throughout}) forward00=$fin block=f2-b01 tensor_sha256=$tens file_sha256=$file seconds=$(($(date +%s) - t0)) ended=$(date -u +%FT%TZ)" > $OUT/RESULT
else
  echo "FAIL $S-s$K $TAG host=$(hostname -s) cpus=$CPUS loop=$LOOP read_back=$back why=${why:-no state line}: $(tail -2 $OUT/run.log 2>/dev/null | tr '\n' ' ' | cut -c1-300) | $(tail -2 $OUT/py.log | tr '\n' ' ' | cut -c1-300)" > $OUT/RESULT
fi
cat $OUT/RESULT
