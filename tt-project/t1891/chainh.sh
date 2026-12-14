#!/bin/bash
# t1891 device check of the land head (the 4x8 preset's reference voice encoder unsharded): one broker job through the
# kit, quiet timing on. usage: chainh.sh <tag> <tree dir> <sha12> <arm> <tries> <title> [VAR=value ...]
set -u
K=/home/smarton/fasth3/tt-metal/tt-project/harness/templates/broker-box/send.sh
L=/mnt/raid/smarton/fasth3-d30u08
B=${CHAINH_BUILD:-$L/build-a29b7b89691c}
TAG=$1 TREE=$2 SHA=$3 ARM=$4 TRIES=$5 TITLE=$6; shift 6
BROKER_BOX_QUIET=${CHAINH_QUIET:-1} "$K" run yyz2-d30u08 1891 "$TAG" 570 "$TITLE" -- \
  env "$@" bash $L/t1891/bin/job1891.sh "$TREE" "$SHA" $B "$ARM" "$TRIES"
echo "CHAIN $TAG send rc: $?"
rc=$(timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "cat $L/t1891/rc/$TAG" 2>/dev/null)
echo "CHAIN $TAG rc: ${rc:-unread}"
echo "CHAIN done"
