#!/bin/bash
# chain1691.sh: FastH3 task 1691, project host side (after t1678/chain1678.sh and chainall1678.sh). Lane yyz2-d30u08,
# compare box yyz2-c31u02. No CPU step on yyz2-d30u08's host besides the job itself and rsync's reads.
#   a) route test, room on the lane's disk (read only), then drive1691.py and job1691.sh to $T/in/t1691 (sha256 compared)
#   b) ONE device job, one hold of the lane lock: `ttp lock yyz2-d30u08 -- bash chain1691.sh _job <tag>`, which is
#      ssh $BOX 'bash $T/in/t1691/job1691.sh <tag>'. It is sent again only while nothing was opened (the box's
#      DEVICE-JOBS did not grow and the job left no RESULT1691): after 76 or a lost ssh three times at most, after 7
#      once, after 75 (the lane lock busy through a 50 min wait, or the box's own lock busy) eight times, 60 s apart. No job is sent at all if DEVICE-JOBS already has more than CHAIN1691_ALLOW lines
#      (default 0; 1 for the task's second job).
#   c) fetch the small results (arm.json, twin.json, refusal.json, blocks/meta.json, the job's records and log tails)
#      to /home/smarton/fasth3/data/t1691/job1.
#   d) the dumps: v00.pt of every arm that has one and the block samples of the rule's arm P (arm-P, else arm-Pc, else
#      arm-F), pulled here in holds of the lane lock of under 5 min, pushed to yyz2-c31u02 $AD under its shared lock.
#   e) the compare on yyz2-c31u02, detached at nice 19 on 4 threads: cmp1691.py (velocity rows per pool against the
#      fp32 forward00) and task 1678's bin/cmpblk1678.py (per-block samples: S = task 1678's arm-S dumps, the same twin
#      in bytes; P = this job's arm). The tables come to $D/cmp.
#   f) last line `CHAIN1691 done rc=<n>`: 0 when rows.json was fetched, else 1.
# Markers in $D/marks make a second start resume; with a line in DEVICE-JOBS a second start sends no job.
# An ssh that fails is a route problem: tried again, then exit 1; no box is marked down. The chain signals nothing on
# either box: a job ends by itself (300 s gate + 600 s body at most).
# Usage, from /home/smarton/fasth3/tt-metal:
#   tt-project/harness/bin/ttp detach chain1691 --idle-ok "waits on the lane job" -- bash tt-project/t1691/chain1691.sh
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; H=$P/t1691; TTP=$P/harness/bin/ttp
BOX=yyz2-d30u08; LOCK=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; R=$T/out/t1691
A=yyz2-c31u02; ABOX=bh-glx-803-c31u02; AT=/mnt/raid/smarton/fasth3-t1678; AD=$AT/dev1691
D=/home/smarton/fasth3/data/t1691; F=$D/job1; M=$D/marks
ALLOW=${CHAIN1691_ALLOW:-0}
SSHO="-o BatchMode=yes -o ConnectTimeout=15"
SSH="ssh $SSHO"
RS=(nice -n 19 rsync -a --partial --timeout=120 --max-size=20m --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
BIG=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
INC=(--include=E.npy --include='B[0-9][0-9].npy' --include='R[0-9][0-9].npy' --include='layout-*.npy' --include=meta.json '--exclude=*')
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }

if [ "${1:-}" = _job ]; then
  # inside the lock: _job <tag>. The job is sent only over a route that answers (none in 5 tries: 74, not started).
  # After a lost ssh the lock is kept until the body has ended on the box, so nobody starts on chips it still holds.
  tag=$2
  up=; for _ in 1 2 3 4 5; do if $SSH $BOX true; then up=1; break; fi; sleep 15; done
  [ -n "$up" ] || { echo "chain1691 _job: no ssh route to $BOX in 5 tries; the job was not started"; exit 74; }
  $SSH -o ServerAliveInterval=30 $BOX "bash $T/in/t1691/job1691.sh $tag"; rc=$?
  if [ $rc = 255 ]; then
    for _ in $(seq 64); do sleep 15; $SSH $BOX "flock -n $T/job.lock true" && break; done
  fi
  exit $rc
fi

fin() { echo "CHAIN1691 done rc=$1"; exit $1; }
trap 'fin 143' TERM
trap 'fin 130' INT
trap 'fin 129' HUP
case $ALLOW in 0|1) ;; *) say "CHAIN1691_ALLOW: 0 or 1"; fin 1 ;; esac
mkdir -p $D/chain $F/logs $M $D/cmp || fin 1

on() {  # on <remote command>: again only when ssh itself failed (255), 5 tries 20 s apart
  local i rc=255
  for i in 1 2 3 4 5; do $SSH $BOX "$1"; rc=$?; [ $rc = 255 ] || return $rc; [ $i = 5 ] || sleep 20; done
  return 255
}
rs() {  # rs <what> <rsync args...>: 5 tries 20 s apart
  local what=$1 i rc=1; shift
  for i in 1 2 3 4 5; do
    "${RS[@]}" "$@" >> $D/chain/rsync.log 2>&1; rc=$?
    [ $rc = 0 ] && return 0
    say "$what: rsync try $i of 5 rc=$rc: $(tail -n 1 $D/chain/rsync.log | cut -c1-160)"; [ $i = 5 ] || sleep 20
  done
  return $rc
}
lk() { timeout 290 $TTP lock --shared $A -- timeout 280 "$@"; }   # one hold of the compare box's shared lock
copy() {  # copy <label> <marker> <command...>: rsync in holds of under 5 min until it ends with 0
  local what=$1 mark=$2 i=0 bad=0 rc; shift 2
  [ -e $mark ] && return 0
  while [ $i -lt 90 ]; do
    i=$((i + 1)); "$@" >> $M/rsync.log 2>&1 < /dev/null; rc=$?
    case $rc in
      0) touch $mark; say "$what: kept (round $i)"; return 0 ;;
      124|137|30) bad=0 ;;                       # the hold's time ran out: --partial keeps what came
      75) bad=0; sleep 60 ;;                     # the lock is busy or paused
      *) bad=$((bad + 1)); say "$what: rsync rc=$rc (try $bad of 6): $(tail -n 1 $M/rsync.log | cut -c1-160)"
         [ $bad -ge 6 ] && return 1; sleep 30 ;;
    esac
  done
  say "$what: not complete after 90 rounds"; return 1
}
state() {  # state <tag>: DJ = lines of the box's DEVICE-JOBS, M1 M2 = its RESULT1691, MRC = that tag's rc
  local out
  out=$(on "echo DJ=\$(grep -c . $R/DEVICE-JOBS 2> /dev/null); sed -n '1s/^/M1=/p;2s/^/M2=/p' $R/RESULT1691 2> /dev/null; echo END=1") || return 1
  echo "$out" | grep -q '^END=1$' || return 1
  DJ=$(echo "$out" | sed -n 's/^DJ=//p' | head -n 1); case $DJ in ''|*[!0-9]*) DJ=0 ;; esac
  M1=$(echo "$out" | sed -n 's/^M1=//p' | head -n 1); M2=$(echo "$out" | sed -n 's/^M2=//p' | head -n 1)
  MRC=
  case " $M2 " in *" job=$1 "*) MRC=$(echo "$M2" | sed -n 's/^rc=\([0-9][0-9]*\) .*/\1/p') ;; esac
  return 0
}

# a) the route, the room, then the two files to the lane (no lock: nothing of this touches a chip)
on true || { say "FAILED: no ssh route to $BOX in 5 tries (a route problem; the box is not marked down)"; fin 1; }
FREE=$(on "df -Pk $T | awk 'NR==2 {print \$4}'"); case $FREE in ''|*[!0-9]*) FREE=0 ;; esac
[ $FREE -ge 41943040 ] || { say "FAILED: $BOX:$T has $((FREE / 1048576)) G free, 40 G wanted for four arms of dumps; nothing sent"; fin 1; }
on "mkdir -p $T/in/t1691" || { say "FAILED: mkdir $T/in/t1691 on $BOX"; fin 1; }
rs stage $H/drive1691.py $H/job1691.sh $BOX:$T/in/t1691/ || { say "FAILED: the copy to $BOX:$T/in/t1691 (route)"; fin 1; }
want=$(cd $H && sha256sum drive1691.py job1691.sh)
have=$(on "cd $T/in/t1691 && sha256sum drive1691.py job1691.sh")
[ -n "$want" ] && [ "$want" = "$have" ] || { say "FAILED: the copies on $BOX differ from $H"; fin 1; }
say "staged ($((FREE / 1048576)) G free there): $(echo "$want" | cut -c1-12,65- | tr '\n' ' ')"

# b) the device job
state none || { say "FAILED: no answer from $BOX for the job state (route)"; fin 1; }
DJ0=$DJ; JRC=none; TAGS=; MRC=
if [ $DJ0 -gt $ALLOW ]; then
  say "no job sent: the box's DEVICE-JOBS has $DJ0 line(s), allowed before a job: $ALLOW; marker: ${M1:-none}"
else
  STAMP=$(date +%m%d-%H%M); n=0; n7=0; n75=0; try=0
  while :; do
    try=$((try + 1)); tag=c$STAMP-$try; w=0
    while :; do  # the harness's occupancy rule for a test step on this lane: 75 = stay off for now
      $TTP occupancy $BOX --step test > $D/chain/$tag.occ 2>&1; rc=$?
      [ $rc = 75 ] && [ $w -lt 30 ] || break
      w=$((w + 1)); say "$tag: the lane is occupied (75), wait $w of 30; again in 60 s"; sleep 60
    done
    if [ $rc != 0 ]; then say "$tag: occupancy check rc=$rc: $(tail -n 1 $D/chain/$tag.occ | cut -c1-200); no job sent"; JRC=occupancy-$rc; break; fi
    TAGS="$TAGS $tag"
    $TTP lock --timeout 3000 $LOCK -- bash $H/chain1691.sh _job $tag > $D/chain/$tag.log 2>&1; rc=$?
    say "$tag rc=$rc: $(grep -a . $D/chain/$tag.log 2> /dev/null | tail -n 1 | cut -c1-240)"
    JRC=$rc
    if ! state $tag; then say "$tag: no answer from $BOX for the job state (route); no further job"; break; fi
    if [ -n "$MRC" ]; then JRC=$MRC; say "$tag: the job's marker: $M1 | $M2"; break; fi
    if [ $DJ -gt $DJ0 ]; then say "$tag: the device was opened (DEVICE-JOBS $DJ0 -> $DJ) and the job left no RESULT1691: not sent again"; break; fi
    case $rc in
    75) n75=$((n75 + 1)); [ $n75 -le 8 ] || { say "$tag: the lane was busy through 8 waits of up to 50 min; giving up"; break; } ;;
    76|74|255) n=$((n + 1)); [ $n -le 3 ] || { say "$tag: nothing opened after 3 resends (rc=$rc); giving up"; break; } ;;
    7) n7=$((n7 + 1)); [ $n7 -le 1 ] || { say "$tag: stopped again with nothing opened; giving up"; break; } ;;
    *) say "$tag: the job failed with nothing opened (rc=$rc)"; break ;;
    esac
    say "$tag: nothing was opened (rc=$rc, DEVICE-JOBS still $DJ0); again in 60 s"; sleep 60
  done
fi
$TTP progress report result --key job1691 "rc=$JRC ${M1:-no RESULT1691 line}" > /dev/null 2>&1 || true

# c) the small results
rs fetch --prune-empty-dirs --include='/RESULT1691' --include='/DEVICE-JOBS' \
  --include='/arm-*/' --include='/arm-*/arm.json' --include='/arm-*/twin.json' --include='/arm-*/refusal.json' \
  --include='/arm-*/blocks/' --include='/arm-*/blocks/meta.json' --include='/job-arm-*/' --include='/job-arm-*/*' \
  --exclude='*' $BOX:$R/ $F/ || say "fetch: rsync failed (route); what came is in $F"
for tag in $TAGS; do  # the job's logs, the last 300 kB of each
  on "cd $T/jobs/t1691-$tag 2> /dev/null && for f in job.log run-arm-S.log run-arm-F.log run-arm-P.log run-arm-Pc.log; do [ -e \$f ] || continue; echo \"==== \$f\"; tail -c 300000 \$f; done" > $F/logs/$tag.txt 2> /dev/null
  cp $D/chain/$tag.log $F/logs/$tag.chain.log 2> /dev/null
done
say "fetched to $F: $(cd $F && find . -type f | sort | tr '\n' ' ' | cut -c1-600)"
[ -s $F/RESULT1691 ] || { say "FAILED: no RESULT1691 fetched (job rc=$JRC)"; fin 1; }
L1=$(head -n 1 $F/RESULT1691)
say "result: $(head -n 2 $F/RESULT1691 | tr '\n' ' ' | cut -c1-400)"
ok() { case " $L1 " in *" $1=ok "*) return 0 ;; esac; return 1; }   # ok <S|F|P|Pc>
ok S || { say "FAILED: arm S has no v00 (job rc=$JRC): nothing to compare"; fin 1; }
ARMP=none; if ok P; then ARMP=arm-P; elif ok Pc; then ARMP=arm-Pc; elif ok F; then ARMP=arm-F; fi
say "the rule's arm P is $ARMP"

# d) the dumps: here in holds of the lane lock, then to the compare box under its shared lock
copy "pull v00" $M/pull-v00.ok $TTP lock --timeout 3000 $LOCK -- timeout 240 "${BIG[@]}" --prune-empty-dirs \
  --include='/arm-*/' --include='/arm-*/v00.pt' --exclude='*' $BOX:$R/ $F/ || { say "FAILED: the pull of v00.pt"; fin 1; }
if [ $ARMP != none ]; then
  mkdir -p $F/$ARMP/blocks
  copy "pull blocks $ARMP" $M/pull-blk-$ARMP.ok $TTP lock --timeout 3000 $LOCK -- timeout 240 "${BIG[@]}" "${INC[@]}" \
    $BOX:$R/$ARMP/blocks/ $F/$ARMP/blocks/ || { say "FAILED: the pull of $ARMP's block samples"; fin 1; }
fi
w=0; while $TTP lock --probe $A 2>&1 | grep -q paused && [ $w -lt 60 ]; do w=$((w + 1)); sleep 60; done
lk $SSH $A "[ \"\$(hostname -s)\" = $ABOX ] && mkdir -p $AD/refv $AD/blk && ln -sfn $AT/in/forward00-fp32.pt $AD/refv/forward00.pt" < /dev/null \
  || { say "FAILED: no folder $AD on $A (route or lock)"; fin 1; }
copy "push v00" $M/push-v00.ok lk "${BIG[@]}" --prune-empty-dirs --include='/arm-*/' --include='/arm-*/v00.pt' \
  --include='/arm-*/arm.json' --include='/arm-*/twin.json' --exclude='*' $F/ $A:$AD/ || { say "FAILED: the push of v00.pt"; fin 1; }
copy "push cmp" $M/push-cmp.ok lk "${BIG[@]}" $H/cmp1691.py $A:$AD/ || { say "FAILED: the push of cmp1691.py"; fin 1; }
DEVS="--dev S=$AT/dev/arm-S"
if [ $ARMP != none ]; then
  copy "push blocks $ARMP" $M/push-blk-$ARMP.ok lk "${BIG[@]}" $F/$ARMP/blocks/ $A:$AD/blk/$ARMP/ || { say "FAILED: the push of $ARMP's block samples"; fin 1; }
  DEVS="$DEVS --dev P=$AD/blk/$ARMP"
fi

# e) the compare on the compare box: started detached there, read every 45 s
if [ ! -e $M/cmp.started ]; then
  lk $SSH $A "[ \"\$(hostname -s)\" = $ABOX ] || exit 9; cd $AD || exit 8; rm -f cmp.rc rows.json
    PT=; for PY in $AT/lnk/venv/bin/python /mnt/raid/smarton/fasth3-t1659/cpubf16/venv/bin/python python3; do \$PY -I -B -c 'import torch' 2> /dev/null && { PT=\$PY; break; }; done
    PN=; for PY in $AT/lnk/venv/bin/python /mnt/raid/smarton/fasth3-t1659/cpubf16/venv/bin/python python3; do \$PY -I -B -c 'import numpy' 2> /dev/null && { PN=\$PY; break; }; done
    [ -n \"\$PT\" ] && [ -n \"\$PN\" ] || exit 7
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 setsid nohup nice -n 19 bash -c \
      \"\$PT -I -B $AD/cmp1691.py $AD/rows.json $AD $AD/refv > rows.txt 2>&1; a=\\\$?; \$PN -I -B $AT/bin/cmpblk1678.py --ref $AT/ref $DEVS --out $AD/blk1691.json > blk1691.txt 2>&1; echo \\\$a \\\$? > cmp.rc\" \
      > /dev/null 2>&1 < /dev/null &" < /dev/null
  rc=$?; [ $rc = 0 ] || { say "FAILED: the compare did not start on $A (rc=$rc; 7 = no python with torch and numpy there)"; fin 1; }
  touch $M/cmp.started; say "the compare runs on $A: $DEVS"
fi
n=0; crc=
while [ $n -lt 80 ]; do
  sleep 45; n=$((n + 1))
  crc=$(lk $SSH $A "cat $AD/cmp.rc 2> /dev/null" < /dev/null 2> /dev/null)
  [ -z "$crc" ] || break
done
[ -n "$crc" ] || { say "FAILED: the compare on $A left no cmp.rc in an hour"; fin 1; }
say "the compare ended: velocity rc, block rc = $crc"
for _ in 1 2 3 4 5; do
  lk "${BIG[@]}" --include='rows.json' --include='rows.txt' --include='blk1691.json' --include='blk1691.txt' --include='cmp.rc' \
    --exclude='*' $A:$AD/ $D/cmp/ >> $M/rsync.log 2>&1 < /dev/null && break
  sleep 30
done
grep -a -B10 '^SELFCHECK' $D/cmp/rows.txt 2> /dev/null | tail -n 11 | cut -c1-200
if [ -s $D/cmp/rows.json ]; then say "job rc=$JRC; the tables are in $D/cmp"; fin 0; fi
say "FAILED: no rows.json fetched (job rc=$JRC, compare rc=$crc): $(tail -n 3 $D/cmp/rows.txt 2> /dev/null | tr '\n' ' ' | cut -c1-300)"; fin 1
