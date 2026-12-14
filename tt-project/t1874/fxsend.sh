#!/bin/bash
# Task 1874: sends the fixture job of control (a) through the broker kit once the broker on yyz2-d30u08
# has nothing running or queued (user order o932: the hang reproduction of task 1891 goes first).
# Run detached: ttp detach --step none --idle-ok "waits on the yyz2-d30u08 broker" fx1874a -- fxsend.sh [tag]
set -u
TAG=${1:-fx1}
K=/home/smarton/fasth3/tt-metal/tt-project/harness/templates/broker-box/send.sh
for i in $(seq 1 80); do
  S=$(timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 'tt-device-mcp status' 2> /dev/null)
  if echo "$S" | grep -q '^RUNNING' && echo "$S" | grep -q '^QUEUED'; then
    N=$(echo "$S" | awk '/^RUNNING/ || /^QUEUED/ {s=1; next} /^[A-Z]/ {s=0} s && /^ +[0-9]+ / {n++} END {print n+0}')
    if [ "$N" = 0 ]; then
      echo "fxsend: broker idle at $(TZ=America/Los_Angeles date +%H:%M:%S) PST, sending $TAG"
      BROKER_BOX_Q=/mnt/raid/smarton/fasth3-d30u08/t1874c exec "$K" run yyz2-d30u08 1874 "$TAG" 240 \
        "fixture control (a) carried sum" -- bash /mnt/raid/smarton/fasth3-t1874/fxjob1874.sh
    fi
  fi
  sleep 30
done
echo "fxsend: the broker was never idle in 40 min; nothing sent"
exit 75
