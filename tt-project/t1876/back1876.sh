#!/bin/bash
# back1876.sh [TAG]: task 1876, copy the small files of a device job from yyz2-d30u08 to blx04 (the full dumps stay
# on the box): v.pt, va.pt, scalars.json, points.json, job.rc, job.log, the run logs.
set -uo pipefail
TAG=${1:-dev-f1}; B=yyz2-d30u08; O=/mnt/raid/smarton/fasth3-t1876/out/$TAG
D=/home/smarton/fasth3/data/lightx2v-block-read/dev/$TAG
mkdir -p $D
CP() { timeout 280 ttp copy -- rsync -a --partial --timeout=120 -e "ssh -o BatchMode=yes -o ConnectTimeout=20" "$@"; }
CP $B:$O/points.json $B:$O/job.rc $B:$O/job.log "$B:$O/run-*.log" "$B:$O/DONE-f1" "$B:$O/PARTIAL-f1" "$B:$O/stopped" "$B:$O/failed" "$B:$O/error.txt" \
  $B:$O/blocks-f1/scalars.json $B:$O/blocks-f1/v.pt $B:$O/blocks-f1/va.pt $D/ 2>&1 | grep -v -E "No such file|some files" | tail -n 3
rc=${PIPESTATUS[0]}; echo "[back1876 $TAG $(date +%H:%M:%S)] rc $rc (23 = some of the optional files are not there): $(ls $D | tr '\n' ' ')"
