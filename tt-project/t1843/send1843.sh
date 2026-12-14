#!/bin/bash
# Task 1843: send one device job to tt-buddy's broker on yyz2-d30u08 (order 5651: no direct device job, no private lock).
#   send1843.sh <f1|f2|both> [OUTNAME] [KEY=VALUE ...]     keys: T1843_ADALN, T1843_PRECOMP, T1843_SLOTS, T1843_MID, T1843_REDO,
#   T1843_HIFI4=1 (every compute config at HiFi4; with T1843_APPROX=0 also no approximate math mode), T1843_FEED_PROMPT=1 (the authors' prompt rows in place of ours)
# Arms: dev-blocks (default tables), dev-notables (T1843_ADALN=0 T1843_PRECOMP=0: every block projects its AdaLN on the device).
# The job script ends 0 for its own stop codes (the broker resets the mesh after any other code); the true code is in
# <OUTNAME>/job.rc on the box. Prints "SENT <broker job id> <OUTNAME>"; exit 75 when a check says not now.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; HERE=$P/t1843; BOX=yyz2-d30u08; Q=/mnt/raid/smarton/fasth3-t1843
SSH="timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=12"
MODE=${1:-both}; OUTNAME=${2:-dev-blocks}; shift; shift || true
case $MODE in f1 | f2 | both) ;; *) echo "send1843.sh <f1|f2|both> [OUTNAME] [KEY=VALUE ...]"; exit 2 ;; esac
case $OUTNAME in dev-*) ;; *) echo "OUTNAME must start with dev-"; exit 2 ;; esac
KEYS="T1843_OUTNAME=$OUTNAME"
for kv in "$@"; do
  case $kv in T1843_ADALN=[01] | T1843_PRECOMP=[01] | T1843_REDO=1 | T1843_HIFI4=1 | T1843_APPROX=0 | T1843_FEED_PROMPT=1 | T1843_FEED_PACKED=ref-text-s42-bf16 | T1843_FEED_PACKED=blk-text-s42-fp32 | T1843_SLOTS=[0-9,]* | T1843_MID=[0-9a-z,]* | T1843_B0STEPS=1 | T1843_WREAD=1) KEYS="$KEYS $kv" ;;
    *) echo "key not known: $kv"; exit 2 ;; esac
done
timeout 40 ttp occupancy $BOX --step test > /dev/null 2>&1 || { echo "occupancy says stay off"; exit 75; }
timeout 60 $P/harness/bin/fasth3-warm-cover $BOX > /dev/null 2>&1 || { echo "warm-cover says not now"; exit 75; }
FASTH3_LINT_CALLER=$HERE/send1843.sh timeout 120 bash $P/harness/templates/device-lint.sh $BOX --timeout 600 t1843 \
  bash $Q/bin1843/devjob1843.sh $MODE > $HERE/tmp/lint.txt 2>&1 || { c=$?; echo "device-lint refuses ($c): $(tail -n 1 $HERE/tmp/lint.txt | cut -c1-300)"; [ $c = 75 ] && exit 75; exit 6; }
OUT=$($SSH $BOX "mkdir -p $Q/cwd && cd $Q/cwd && tt-device-mcp run-bg -w $Q/cwd -e $Q/job.env -t 600 --preemptable 'c=0; $KEYS bash $Q/bin1843/devjob1843.sh $MODE || c=\$?; case \$c in 7|75) exit 0 ;; esac; exit \$c'" 2>&1)
rc=$?
ID=$(echo "$OUT" | grep -oE '\b[0-9]{3,}\b' | head -n 1)
echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S PST') $MODE $KEYS -> rc $rc id ${ID:-?}: $(echo "$OUT" | tr '\n' ' ' | cut -c1-300)" >> $HERE/tmp/sent.log
[ $rc = 0 ] && [ -n "$ID" ] || { echo "submit failed (rc $rc): $(echo "$OUT" | tail -n 2 | cut -c1-300)"; exit 6; }
echo "SENT $ID $OUTNAME"
