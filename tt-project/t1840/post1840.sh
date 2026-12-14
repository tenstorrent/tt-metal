#!/bin/bash
# Task 1840: the read side, from blx04 (run detached). No device: file copies and CPU reads on yyz2-c21u08.
#   put    the read kit into the box folder t1840/post (read1840.py, box1840.sh, task 1815's read1815.py, enc1781a.py,
#          bgstab.py and its two check clips); file copies into our own folder need no box lock (update 21:20 PST 12-13)
#   check  box1840.sh check, then its figures against task 1815's recorded ones (the reader reads as it did there)
#   wait   until the picture job (chain1840.sh's ab, ab-2 or ab-3) has ended rc 0
#   reads  box1840.sh all under the box's cpu lock; when the lock waits over 5 minutes, without it (same update; the
#          reads are at nice 19 either way); its steps resume by their .ok files
#   fetch  rows, looks, pairs and the step logs to /home/smarton/fasth3/data/flash-skipmax
# Exit 0 done, 5 the picture job did not end rc 0, 6 the check differs or a read step failed, 7 the box was not reached.
set -u
BOX=yyz2-c21u08
T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t1840; X=$Q/post
D=/home/smarton/fasth3/tt-metal/tt-project/t1840
K=/home/smarton/fasth3/data/flash-4step-twothirds/stage/post
R=/home/smarton/fasth3/data/flash-skipmax
C=$R/chain
RUN=${TTP_RUN_DIR:-/home/smarton/fasth3/tt-metal/tt-project/state/runs/7190}
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
RS="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
say() { echo "post1840 $(now): $*"; }
fin() { say "end rc $1"; echo "POST1840 DONE rc=$1"; exit $1; }
mkdir -p $R/rows $R/looks $R/pairs $R/boxlog $R/post

# put
ok=
for i in 1 2 3 4; do
  $SSH $BOX "mkdir -p $X/val" && \
  ttp copy -- rsync -a --partial -e "$RS" $D/read1840.py $D/box1840.sh $K/read1815.py $K/enc1781a.py $K/bgstab.py $BOX:$X/ >> $R/post/put.log 2>&1 && \
  ttp copy -- rsync -a --partial -e "$RS" $K/val/ $BOX:$X/val/ >> $R/post/put.log 2>&1 && { ok=1; break; }
  say "put: try $i failed"; sleep 20
done
[ -n "$ok" ] || { say "the read kit did not reach the box"; fin 7; }
say "put done"

box() { # <log name> <box1840.sh mode>: 0 done, 6 a step failed, 74 lane closed, 75 lock busy, 255 not reached
  local rc
  ttp lock --cpu --timeout 300 $BOX -- $SSH $BOX "bash $X/box1840.sh $2" >> $R/post/$1.log 2>&1; rc=$?
  if [ $rc = 75 ]; then
    say "$1: the cpu lock waited over 5 minutes: run without it at nice 19 (update 21:20 PST)"
    $SSH $BOX "bash $X/box1840.sh $2" >> $R/post/$1.log 2>&1; rc=$?
  fi
  return $rc
}

# check
if [ ! -e $R/post/check.ok ]; then
  for i in 1 2 3; do
    box check check; rc=$?
    [ $rc = 0 ] || [ $rc = 6 ] && break
    say "check: rc $rc, try $i"; sleep 45
  done
  $SSH $BOX "cat $X/rows/check.json" > $R/rows/check.json 2> /dev/null
  python3 -I - $R/rows/check.json <<'PY' || { say "the reader's check differs from task 1815's recorded figures: $(head -c 300 $R/rows/check.json)"; fin 6; }
import json, sys
d = json.load(open(sys.argv[1]))
fg, fo = d["fine_gray"], d["flt_own"]
ok = abs(fg[0] - 0.0685) <= 0.002 and abs(fg[1] - 0.0959) <= 0.002 and abs(fo - 0.030969) <= 0.001
print("check", fg, fo, "ok" if ok else "DIFFERENT")
sys.exit(0 if ok else 1)
PY
  touch $R/post/check.ok
fi
say "check ok: $(tr -d '\n' < $R/rows/check.json | cut -c1-200)"

# wait for the picture job
for i in $(seq 1 150); do   # 75 min at most
  for n in ab ab-2 ab-3; do [ "$(cat $C/$n.rc 2> /dev/null)" = 0 ] && break 2; done
  if [ -e $RUN/chain1840c.rc ] || [ -e $RUN/chain1840d.rc ]; then
    sleep 5
    for n in ab ab-2 ab-3; do [ "$(cat $C/$n.rc 2> /dev/null)" = 0 ] && break 2; done
    [ -e $C/chain.again ] || { say "the chain ended and the picture job has no rc 0: $(tail -n 1 $RUN/chain1840c.log | cut -c1-200)"; fin 5; }
  fi
  [ $i -lt 150 ] || { say "the picture job did not end in 75 min"; fin 5; }
  sleep 30
done
say "the picture job ended rc 0"

# reads
rc=1
for i in 1 2 3 4; do
  box reads all; rc=$?
  say "reads: try $i rc $rc: $(grep -a 'BOX1840 END' $R/post/reads.log | tail -n 1 | cut -c1-200)"
  [ $rc = 0 ] && break
  sleep 30
done

# fetch (whatever is there, also after a failed step)
for i in 1 2 3; do
  ttp copy -- rsync -a --partial -e "$RS" $BOX:$X/rows/ $R/rows/ >> $R/post/fetch.log 2>&1 && \
  ttp copy -- rsync -a --partial -e "$RS" $BOX:$X/log/ $R/boxlog/ >> $R/post/fetch.log 2>&1 && \
  ttp copy -- rsync -a --partial -e "$RS" $BOX:$X/looks/ $R/looks/ >> $R/post/fetch.log 2>&1 && \
  ttp copy -- rsync -a --partial -e "$RS" $BOX:$X/pairs/ $R/pairs/ >> $R/post/fetch.log 2>&1 && { say "fetch done"; break; }
  say "fetch: try $i failed"; sleep 20
done
[ $rc = 0 ] || fin 6
fin 0
