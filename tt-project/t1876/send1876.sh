#!/bin/bash
# Task 1876: send one device job to tt-buddy's broker on yyz2-d30u08 (no direct device job, no private lock).
#   send1876.sh [TAG] [KEY=VALUE ...]     TAG default dev-f1; keys: T1876_OWN=1, T1876_FEED_PACKED=<folder under in/>,
#   T1876_SLOTS, T1876_MID, T1876_REDO=1
# The job script ends 0 for its own stop codes; the true code is in out/<TAG>/job.rc on the box.
# Prints "SENT <broker job id> <TAG>"; exit 75 when a check says not now.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; HERE=$P/t1876; BOX=yyz2-d30u08; Q=/mnt/raid/smarton/fasth3-t1876
SSH="timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=12"
TAG=${1:-dev-f1}; shift || true
case $TAG in dev-*) ;; *) echo "send1876.sh [TAG] [KEY=VALUE ...] (TAG starts with dev-)"; exit 2 ;; esac
KEYS=
for kv in "$@"; do
  case $kv in T1876_OWN=1 | T1876_OWN_PROMPT=1 | T1876_REDO=1 | T1876_FEED_PACKED=[a-z0-9-]* | T1876_SLOTS=[0-9,]* | T1876_MID=[0-9a-z,]*) KEYS="$KEYS $kv" ;;
    *) echo "key not known: $kv"; exit 2 ;; esac
done
mkdir -p $HERE/tmp
timeout 40 ttp occupancy $BOX --step test > $HERE/tmp/occupancy.txt 2>&1 || { echo "occupancy says stay off: $(tail -n 1 $HERE/tmp/occupancy.txt | cut -c1-200)"; exit 75; }
timeout 60 $P/harness/bin/fasth3-warm-cover $BOX > $HERE/tmp/warm-cover.txt 2>&1 || { echo "warm-cover says not now: $(tail -n 1 $HERE/tmp/warm-cover.txt | cut -c1-200)"; exit 75; }
FASTH3_LINT_CALLER=$HERE/send1876.sh timeout 120 bash $P/harness/templates/device-lint.sh $BOX --timeout 600 t1876 \
  bash $Q/bin1876/devjob1876.sh $TAG > $HERE/tmp/lint.txt 2>&1 || { c=$?; echo "device-lint refuses ($c): $(tail -n 1 $HERE/tmp/lint.txt | cut -c1-300)"; [ $c = 75 ] && exit 75; exit 6; }
OUT=$($SSH $BOX "mkdir -p $Q/cwd && cd $Q/cwd && tt-device-mcp run-bg -w $Q/cwd -e $Q/job.env -t 600 --preemptable 'c=0; $KEYS bash $Q/bin1876/devjob1876.sh $TAG || c=\$?; case \$c in 7|75) exit 0 ;; esac; exit \$c'" 2>&1)
rc=$?
ID=$(echo "$OUT" | grep -oE '\b[0-9]{3,}\b' | head -n 1)
echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S PST') $TAG $KEYS -> rc $rc id ${ID:-?}: $(echo "$OUT" | tr '\n' ' ' | cut -c1-300)" >> $HERE/tmp/sent.log
[ $rc = 0 ] && [ -n "$ID" ] || { echo "submit failed (rc $rc): $(echo "$OUT" | tail -n 2 | cut -c1-300)"; exit 6; }
echo "SENT $ID $TAG"
