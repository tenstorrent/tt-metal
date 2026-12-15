#!/bin/bash
# t1891 job s1 (yyz2-d30u08, through the broker only, one job, sized to end by itself): on the exact landing head, on
# serving's device set (ring, 4352 B, l1_small 32768, 640 MiB), task 1916's cell LightX2V voice + first + last, seed
# 42: lazy (split off), lazys (split on by key), first (split off, the start order of serving).
# usage: chains1.sh <tag> <arms>
set -u
K=/home/smarton/fasth3/tt-metal/tt-project/harness/templates/broker-box/send.sh
L=/mnt/raid/smarton/fasth3-d30u08; TAG=${1:-s1}; ARMS=${2:-lazy,lazys,first}
BROKER_BOX_QUIET=1 "$K" run yyz2-d30u08 1891 "$TAG" 570 "t1891 $TAG: head 5b8e5dee0004, ring set, voice + first + last, arms $ARMS" -- \
  bash $L/t1891/bin/job1891s.sh $L/t1891/tree-5b8e5dee0004 5b8e5dee0004 $L/build-91b739f8f40b "$ARMS" voice serving lx 1 0
echo "CHAIN $TAG send rc: $?"
rc=$(timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "cat $L/t1891/rc/$TAG" 2>/dev/null)
echo "CHAIN $TAG rc: ${rc:-unread}"
echo "CHAIN done"
