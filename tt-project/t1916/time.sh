#!/bin/bash
# t1916 seconds cell (step 3d): one broker job on yyz2-d30u08, sent with the quiet option, both arms inside it
# (time1916.py). One try: a stopped job is sent again by hand under a new tag.
# usage: time.sh <tag> [arms] [pairs]   (under `ttp detach --step none --idle-ok ...`; rows in tt-project/t1916/rows/)
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); K=/home/smarton/fasth3/tt-metal/tt-project/harness/templates/broker-box
export BROKER_BOX_STATE=$D/broker BROKER_BOX_QUIET=1
BOX=yyz2-d30u08; L=/mnt/raid/smarton/fasth3-d30u08; Q=$L/t1916; SHA=03e000630779; TREE=$Q/tree-$SHA; B=$L/build-a29b7b89691c
tag=${1:?tag}; arms=${2:-first}; pairs=${3:-4}; fsdp=${4:-}
mkdir -p $D/broker $D/rows
seen=0; clear=0
while :; do # box order: while a task 1908 job runs or waits, send only after two reads 40 s apart show none
  s=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX "tt-device-mcp status" 2> /dev/null | sed -n '/^RUNNING/,/^RECENT/p')
  if echo "$s" | grep -q '/t1908/'; then seen=1; clear=0; else clear=$((clear + 1)); fi
  [ $seen = 0 ] && break
  [ $clear -ge 2 ] && break
  sleep 40
done
$K/send.sh run $BOX 1916 $tag 570 "t1916 seconds before and after $tag" -- env T1916_PAIRS=$pairs T1916_FSDP=$fsdp bash $Q/bin/jobt1916.sh $TREE $SHA $B $arms fl serving lx 0
rc=$?; echo "time: $tag rc $rc at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX "cat $Q/out/$tag/rows.jsonl; grep -E \"^jobt1916|=== arm|QUIET \" $Q/out/$tag/job.log | cut -c1-600; grep t1916-$tag $L/quiet/rows.log | tail -n 30" > $D/rows/$tag.jsonl 2> /dev/null
echo "time: $tag rows $(grep -c '"kind": "clip"' $D/rows/$tag.jsonl)"
exit $rc
