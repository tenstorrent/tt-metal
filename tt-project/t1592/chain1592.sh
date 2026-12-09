#!/bin/bash
# Chain for one lane ($LANE): waits for the lane READY marker, then sends
# the decode job (job1592.sh), each send its own direct run of at most 570 s under `ttp lock yyz2-$LANE` (the lock is
# free for Quad between sends), again while it stops on time. Then it copies the records and the rule clip's frames
# back and runs the rows script. It judges nothing and lands nothing.
# Usage: ttp detach <name> --idle-ok "waits on the lane" -- <this file by its full path> <lane>
set -uo pipefail
case ${1:-} in [a-z][0-9][0-9]u[0-9][0-9]) LANE=$1; shift ;; esac
P=/home/smarton/fasth3/tt-metal/tt-project; LANE=${LANE:?d30u08 or c21u08}; BOX=yyz2-$LANE; T=/mnt/raid/smarton/fasth3-$LANE
D=/home/smarton/fasth3/data/t1592/$LANE; L=dec1592; ENVF=t1592.env; OLD=/home/smarton/fasth3/data/t1549/out
ROWS=/home/smarton/fasth3/private/mystic-ref/decode-1592/$LANE
HERE=$(cd "$(dirname "$0")" && pwd)
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
chain_log1592() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }

if [ "${1:-}" = _job ]; then
  # inside the lock: the job itself; after a lost ssh the lock is kept until the job has ended on the box (it ends by
  # itself inside its budget), so the other side never starts on chips our job still holds
  shift
  $SSH -o ServerAliveInterval=30 $BOX $T/in/t1592/job1592.sh run "$@"; rc=$?
  if [ $rc = 255 ]; then
    for _ in $(seq 42); do sleep 15; $SSH $BOX "flock -n $T/job.lock true" && break; done
  fi
  exit $rc
fi
mkdir -p $D/chain $D/out/$L $ROWS

# 1. the lane READY marker (present only while the lane proof clip equals its reference twin)
i=0
until $SSH $BOX "test -e $T/READY"; do
  i=$((i + 1)); [ $i -ge 360 ] && { chain_log1592 "CHAIN_FAIL no READY marker on $BOX after 6 h"; exit 3; }
  [ $((i % 20)) = 1 ] && chain_log1592 "waiting for $BOX:$T/READY"
  sleep 60
done
chain_log1592 "READY: $($SSH $BOX "head -n 1 $T/READY" | cut -c1-200)"

job() {  # job <tag>: 0 done, 7 stopped on time, 255 ssh lost, else failed
  local tag=$1 rc n=0
  while :; do
    $P/harness/bin/ttp occupancy $BOX --step test > $D/chain/$tag.occ 2>&1; rc=$?
    [ $rc = 0 ] || [ $rc = 75 ] || { chain_log1592 "$tag: occupancy check rc=$rc: $(tail -n 1 $D/chain/$tag.occ | cut -c1-200)"; return 90; }
    if [ $rc = 0 ]; then
      $P/harness/bin/ttp lock $BOX -- $HERE/chain1592.sh $LANE _job $tag 570 $L $ENVF > $D/chain/$tag.log 2>&1; rc=$?
    fi
    [ $rc = 75 ] || break
    n=$((n + 1)); [ $n -ge 36 ] && break
    chain_log1592 "$tag: the box or its lock is busy (75), try $n; again in 5 min"; sleep 300
  done
  chain_log1592 "$tag rc=$rc: $(grep -a . $D/chain/$tag.log | tail -n 1 | cut -c1-220)"
  $P/harness/bin/ttp progress report result --key "$LANE-$tag" "$BOX job $tag rc=$rc: $(grep -a . $D/chain/$tag.log | tail -n 1 | cut -c1-160)" > /dev/null 2>&1 || true
  return $rc
}

# 2. the decode job, sent again while it stops on time (the arms done and the caches stay on the box)
i=0; FAIL=0
if $SSH $BOX "test -e $T/out/$L/done"; then chain_log1592 "$L: done already"; else
  while :; do
    i=$((i + 1)); job a$i-$(date +%H%M%S); rc=$?
    [ $rc = 0 ] && break
    { [ $rc = 7 ] || [ $rc = 255 ]; } && [ $i -lt 6 ] && continue
    chain_log1592 "CHAIN_FAIL $L: job $i of at most 6 ended rc=$rc"; FAIL=5; break
  done
fi

# 3. the records, then the rule clip frames: an arm whose crc32 equals a decode already kept under $OLD
# takes that file, any other comes over the link and is checked against its record
rsync -a -e "$SSH" --include='*.json' --include='*.jsonl' --include=stopped --include=done --exclude='*' \
  $BOX:$T/out/$L/ $D/out/$L/ || chain_log1592 "records: copy rc=$?"
crc() { python3 -c '
import sys, zlib
c = 0
with open(sys.argv[1], "rb") as f:
    while b := f.read(1 << 24):
        c = zlib.crc32(b, c)
print(f"{c:08x}")' "$1"; }
for a in off hifi4 attn; do
  f=$D/out/$L/ref-$a.yuv; [ -s $f ] && continue
  want=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["runs"][0]["crc32"])' $D/out/$L/ref-$a.json 2> /dev/null)
  [ -n "$want" ] || { chain_log1592 "ref-$a: no record"; FAIL=${FAIL/0/6}; continue; }
  for o in $OLD/O/ref-off.yuv $OLD/O/ref-default.yuv; do
    [ "$(crc $o)" = "$want" ] && { ln -sf $o $f; chain_log1592 "ref-$a $want: the bytes of $o, linked"; continue 2; }
  done
  $SSH $BOX "nice -n 19 zstd -3 -T2 -c $T/out/$L/ref-$a.yuv" | zstd -d -c > $f.tmp
  if [ "$(crc $f.tmp)" = "$want" ]; then mv $f.tmp $f; chain_log1592 "ref-$a $want: copied, $(stat -c %s $f) bytes"
  else chain_log1592 "ref-$a: the copy does not carry crc32 $want"; rm -f $f.tmp; FAIL=${FAIL/0/6}; fi
done

# 4. the rows and the stack videos, by task 1549's conventions
if [ -e $D/out/$L/ref-off.yuv ] && [ -e $D/out/$L/ref-hifi4.yuv ] && [ -e $D/out/$L/ref-attn.yuv ]; then
  TTP_TASK_ID=1592 $P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I $HERE/rows1592.py \
    $D/out/$L $ROWS > $D/chain/rows.log 2>&1 || { chain_log1592 "rows: rc=$?: $(tail -n 1 $D/chain/rows.log | cut -c1-200)"; FAIL=${FAIL/0/7}; }
  grep -aE '^(off|hifi4|attn) ' $D/chain/rows.log | cut -c1-200
  $P/harness/bin/ttp progress report result --key rows1592-$LANE "rule-clip rows of served, all-HiFi4 and attention-only: $ROWS/rows/rule-clip-ref.json" > /dev/null 2>&1 || true
fi
[ "$FAIL" = 0 ] && chain_log1592 "CHAIN_DONE" || chain_log1592 "CHAIN_END with a failure ($FAIL)"
exit $FAIL
