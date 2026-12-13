#!/bin/bash
# task 1757: room on the lane, then the staging. Run under `ttp lock --cpu yyz2-c21u08`.
# usage: prep1757.sh [noroom] ; the removal list stays on the lane as t1757/removed-frames-<stamp>.txt
set -u
cd /home/smarton/fasth3/tt-metal || exit 3
D=tt-project/t1757
say() { echo "prep1757 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
if [ "${1:-}" != noroom ]; then
  say "room"
  timeout 900 ssh -o BatchMode=yes -o ConnectTimeout=20 yyz2-c21u08 "mkdir -p /mnt/raid/smarton/fasth3-c21u08/t1757 && bash -s go" < $D/room1757.sh
  say "room rc $?"
fi
say "stage"
tt-project/harness/bin/fasth3-cpu bash $D/stage1757.sh; rc=$?
say "stage rc $rc"
exit $rc
