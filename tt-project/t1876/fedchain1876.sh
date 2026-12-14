#!/bin/bash
# fedchain1876.sh [TAG]: task 1876, after the fed-arm device job was sent: waits for its job.rc on yyz2-d30u08 (at most
# 700 s), writes the row subset of its dump there (same layout call as dev-f1-ptext, 1 thread, nice 19), copies v.pt and
# the logs to blx04 (back1876.sh) and round 1 of the subset (head and blocks 0-5) to blx04 and yyz2-d26u08 (hop1876.sh).
# Prints one line per step; ends "[fedchain1876 ...] rc <job> <subset> <back> <hop>".
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
TAG=${1:-dev-fed}
D=/mnt/raid/smarton/fasth3-t1876
SSH() { timeout "$1" ssh -o BatchMode=yes -o ConnectTimeout=20 yyz2-d30u08 "$2" 2>&1 | grep -v 'mux_client\|ControlSocket'; return "${PIPESTATUS[0]}"; }
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
j=none
for i in $(seq 1 35); do
  j=$(SSH 30 "cat $D/out/$TAG/job.rc 2>/dev/null" | tail -n 1); [ -n "$j" ] && break; j=none; sleep 20
done
echo "[fedchain1876 $TAG $(now)] job.rc $j: $(SSH 30 "ls $D/out/$TAG/blocks-f1 2>/dev/null | wc -l; tail -n 2 $D/out/$TAG/job.log | cut -c1-200" | tr '\n' ' ')"
[ "$j" = 0 ] || { echo "[fedchain1876 $TAG $(now)] rc $j - - -"; exit 7; }
SSH 1500 "cd $D && nice -n 19 env -i PATH=/usr/bin:/bin HOME=$D/tmp OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /mnt/raid/smarton/fasth3-d30u08/venv/bin/python -I -B bin1876/sub1876.py out/$TAG/blocks-f1 out/$TAG/sub --layout text:0:1272,audio:2280:2636,video:1272:2280+2636:34892 > out/$TAG/sub.log 2>&1; rc=\$?; tail -n 2 out/$TAG/sub.log | cut -c1-200; exit \$rc"; s=$?
echo "[fedchain1876 $TAG $(now)] subset rc $s"
bash "$HERE/back1876.sh" "$TAG" 2>&1 | grep -v 'mux_client\|ControlSocket' | tail -n 2 | cut -c1-200; b=${PIPESTATUS[0]}
HOP_ROUNDS=1 bash "$HERE/hop1876.sh" "$TAG" 2>&1 | grep -v 'mux_client\|ControlSocket' | tail -n 2 | cut -c1-200; h=${PIPESTATUS[0]}
echo "[fedchain1876 $TAG $(now)] rc $j $s $b $h"
[ $s = 0 ] && [ $b = 0 ] && [ $h = 0 ]
