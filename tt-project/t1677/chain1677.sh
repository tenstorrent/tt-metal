#!/bin/bash
# chain1677.sh (project host, detached): task 1677's ONE device job on yyz2-d30u08, the copy back and the measure.
#   chain1677.sh              prepare, the one job under `ttp lock yyz2-d30u08`, fetch, raw export + kept share
#   chain1677.sh _job <tag> <budget>   (inside `ttp lock`) the job by ssh
# A send that opened no device (no jobs/<tag>/OPENED on the lane) is not the job and is sent again; once a send opened
# the device, job.result is written and no job is ever sent again (RULE-1677.txt). No lock is held across a copy or a
# CPU step. Parts from tt-project/t1672/chain1672.sh.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
H=$P/t1677
A=yyz2-d30u08
LK=yyz2-d30u08
F=/mnt/raid/smarton/fasth3-d30u08
D=/home/smarton/fasth3/data/t1677/chain
R=/home/smarton/fasth3/data/t1677/out/fl1677a
Q=/home/smarton/fasth3/data/t1677/post
LABEL=fl1677a
BUD=570
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
TTP=$(command -v ttp || echo $P/harness/bin/ttp)
say() { echo "[chain1677] $(TZ=America/Toronto date '+%H:%M:%S %Z') $*"; }
STOP=0
trap 'STOP=1' TERM INT HUP
# The route to the lane is a forward on the user's Mac: a lost route is no fault of the box. reach waits for it with
# no lock held, a read-only test once a minute; it returns 7 when a stop is asked.
reach() {
  local told=0
  while ! timeout 30 $SSH $A true < /dev/null > /dev/null 2>&1; do
    [ $STOP = 0 ] || return 7
    [ $told = 1 ] || { told=1; say "the route to $A is down: waiting for it, no lock held"; }
    sleep 60
  done
  [ $told = 0 ] || say "the route to $A is back"
  return 0
}

if [ "${1:-}" = _job ]; then
  tag=$2; bud=$3
  t0=$(date +%s)
  say "job $tag starts (budget $bud s, host load $(cut -d' ' -f1 /proc/loadavg))"
  # the body may wait up to 300 s for Quad's soak before its budget starts
  timeout -s TERM -k 5 $((bud + 330)) $SSH -o ServerAliveInterval=30 $A $F/bin/job1677.sh $tag $bud < /dev/null &
  sp=$!
  sent=0
  stopjob() {
    sent=1
    say "stop asked: writing the job's stop file"
    $SSH $A "mkdir -p $F/t1677/jobs/$tag && echo 'the chain was asked to stop' > $F/t1677/jobs/$tag/stop-request" < /dev/null
  }
  while [ -d /proc/$sp ]; do
    [ $STOP = 1 ] && [ $sent = 0 ] && stopjob
    sleep 2
  done
  wait $sp
  rc=$?
  case $rc in
    255 | 124 | 137 | 143)
      say "ssh ended $rc: the job may still run; waiting for its lock on the lane"
      while [ "$(date +%s)" -lt $((t0 + bud + 360)) ]; do
        $SSH $A "flock -n $F/job.lock true" < /dev/null && break
        sleep 10
      done
      ;;
  esac
  say "job $tag ended rc $rc after $(($(date +%s) - t0)) s"
  exit $rc
fi

mkdir -p $D $R/frames $Q/clips $Q/kept || exit 3
exec 9> $D/chain.lock
flock -n 9 || { say "another chain1677 runs"; exit 75; }
end() { say "$1"; echo "$1" > $D/CHAIN-END; exit $2; }
rm -f $D/CHAIN-END

# 1. prepare (no lock): the driver, the job body and task 1668's cases.json to the lane (the lane's own in/cases.json
# has one more case; its ex4 entry is the same), the pictures checked there by sha256
if [ ! -e $D/job.result ] && [ ! -e $D/PREPARED ]; then
  S=$D/send; rm -rf $S; mkdir -p $S/in || exit 3
  cp $H/drive_flash1677.py /home/smarton/fasth3/data/t1445/cases.json $S/in/ && cp $H/job1677.sh $S/ || exit 3
  (cd $S/in && sha256sum drive_flash1677.py > SHA256SUMS) || exit 3
  a=$(sha256sum < /home/smarton/fasth3/data/t1622/frames/ex4-first-z768x1344.png | cut -d' ' -f1)
  b=$(sha256sum < /home/smarton/fasth3/data/t1622/frames/ex4-last-z768x1344.png | cut -d' ' -f1)
  c=$(sha256sum < /home/smarton/fasth3/data/t1445/cases.json | cut -d' ' -f1)
  case $a$b$c in 5d26437ea984*431974964a39*7f0e4d9a9d79*) ;; *) end "the local pictures or cases.json are not task 1668's ($a $b $c): no job" 3 ;; esac
  [ ${#a} = 64 ] && [ ${#b} = 64 ] && [ ${#c} = 64 ] || end "a local sha256 could not be read: no job" 3
  printf '%s  in/frames/ex4-first-z768x1344.png\n%s  in/frames/ex4-last-z768x1344.png\n%s  t1677/in/cases.json\n' $a $b $c > $S/in/IN-SHA256SUMS
  (cd $S && sha256sum job1677.sh > JOB-SHA256SUMS) || exit 3
  try=0
  while :; do
    [ $STOP = 0 ] || exit 7
    reach || exit 7
    try=$((try + 1))
    tar -C $S -cz in job1677.sh JOB-SHA256SUMS | timeout 120 $SSH $A "mkdir -p $F/t1677/in $F/t1677/out $F/t1677/jobs $F/t1677/recv && tar -xz -C $F/t1677/recv && cd $F/t1677/recv && sha256sum -c --quiet JOB-SHA256SUMS && (cd in && sha256sum -c --quiet SHA256SUMS) && cp -f in/drive_flash1677.py in/cases.json in/SHA256SUMS in/IN-SHA256SUMS $F/t1677/in/ && (cd $F && sha256sum -c --quiet t1677/in/IN-SHA256SUMS) && chmod +x job1677.sh && cp -f job1677.sh $F/bin/job1677.sh.new && mv -f $F/bin/job1677.sh.new $F/bin/job1677.sh && echo PREPARED-OK" > $D/prepare.log 2>&1
    grep -q PREPARED-OK $D/prepare.log && break
    say "prepare try $try failed: $(tail -n 2 $D/prepare.log | tr '\n' ' ' | cut -c1-240)"
    [ $try -lt 6 ] || end "the prepare step failed 6 times: no job" 3
    sleep 60
  done
  touch $D/PREPARED
  say "prepared: driver, job body and the input check are on the lane"
fi

# 2. the one job
try=$(ls $D/jobs-t1677-a*.log 2> /dev/null | wc -l)
w0=$(date +%s)
while [ ! -e $D/job.result ]; do
  [ $STOP = 0 ] || exit 7
  try=$((try + 1))
  [ $try -le 40 ] || end "40 sends opened nothing: no job ran" 5
  tag=t1677-a$try
  reach || exit 7
  $TTP occupancy $A --step test > /dev/null 2>&1
  o=$?
  if [ $o != 0 ]; then
    say "occupancy says $o: waiting 5 min"
    try=$((try - 1)); sleep 300; continue
  fi
  s=$(date +%s)
  say "send $try ($tag): asking for the lock $LK"
  $TTP lock --step test $LK -- $H/chain1677.sh _job $tag $BUD > $D/jobs-$tag.log 2>&1 &
  lp=$!
  told=0
  while [ -d /proc/$lp ]; do
    if [ $STOP = 1 ] && [ $told = 0 ]; then told=1; kill -TERM "$lp" 2> /dev/null; fi
    sleep 5
  done
  wait $lp
  r=$?
  g=$(sed -n "s/.*job $tag starts.*/1/p" $D/jobs-$tag.log 2> /dev/null | head -n 1)
  say "send $try ended rc $r after $(($(date +%s) - s)) s (lock wait and job; lock taken: ${g:-no}): $(tail -n 1 $D/jobs-$tag.log | cut -c1-200)"
  # the lane's own record says whether the device was opened and how the body ended
  v=
  while :; do
    reach || exit 7
    v=$(timeout 60 $SSH $A "J=$F/t1677/jobs/$tag; if [ -e \$J/OPENED ] && [ ! -s \$J/result ] && ! flock -n $F/job.lock true; then echo running; else [ -e \$J/OPENED ] && echo opened; [ -s \$J/result ] && cat \$J/result; echo read; fi" < /dev/null)
    x=$?
    [ $x = 0 ] && grep -q '^read$' <<< "$v" && break
    [ $x = 0 ] && [ "$v" = running ] && [ "$(date +%s)" -gt $((s + 7200)) ] && { v=$'opened\nread'; break; }
    sleep 60
  done
  if grep -q '^opened$' <<< "$v"; then
    rr=$(sed -n 's/^rc=\([0-9]*\) .*/\1/p' <<< "$v" | head -n 1)
    [ -n "$rr" ] || rr=6   # opened and no result line: on record as failed
    echo "tag=$tag rc=$rr lockrc=$r asked=$s end=$(date +%s) lane=$(tr '\n' ' ' <<< "$v" | cut -c1-200)" > $D/job.result.tmp
    mv -f $D/job.result.tmp $D/job.result
    say "the one job ($tag) opened the device and ended rc $rr: on record, no further job"
    break
  fi
  say "send $try opened nothing (rc $r): not the job, sent again in 60 s (waited $(($(date +%s) - w0)) s so far)"
  sleep 60
done
tag=$(sed -n 's/^tag=\([^ ]*\) .*/\1/p' $D/job.result)

# 3. fetch (no lock): the job's logs and records first, then the lossless frames of each finished clip
RS=(nice -n 19 rsync -a --partial --timeout=120 -z --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
try=0
until [ -e $D/FETCHED-small ]; do
  [ $STOP = 0 ] || exit 7
  reach || exit 7
  try=$((try + 1))
  timeout 900 "${RS[@]}" --exclude frames $A:$F/t1677/out/$LABEL/ $R/ > $D/fetch-small.log 2>&1 &&
    timeout 300 "${RS[@]}" $A:$F/t1677/jobs/ $D/lane-jobs/ >> $D/fetch-small.log 2>&1 && touch $D/FETCHED-small && break
  say "fetch of the records, try $try: $(tail -n 1 $D/fetch-small.log | cut -c1-200)"
  [ $try -lt 20 ] || end "the records could not be fetched in 20 tries" 4
  sleep 60
done
say "records fetched: $(ls $R/$LABEL-*.json 2> /dev/null | wc -l) clip records"
for j in $R/$LABEL-*.json; do
  [ -e "$j" ] || continue
  n=$(basename $j .json)
  try=0
  until [ -e $D/FETCHED-$n ]; do
    [ $STOP = 0 ] || exit 7
    reach || exit 7
    try=$((try + 1))
    timeout 1500 "${RS[@]}" $A:$F/t1677/out/$LABEL/frames/$n.yuv $A:$F/t1677/out/$LABEL/frames/$n.audio.npy $R/frames/ > $D/fetch-$n.log 2>&1
    if [ "$(stat -c %s $R/frames/$n.yuv 2> /dev/null)" = 376233984 ]; then touch $D/FETCHED-$n; break; fi
    say "fetch of $n, try $try: $(tail -n 1 $D/fetch-$n.log | cut -c1-200)"
    [ $try -lt 12 ] || { say "the frames of $n could not be fetched in 12 tries"; break; }
    sleep 60
  done
done

# 4. measure (project host, nice 19 through fasth3-cpu; task 1668's lines of qual1668.sh): raw export, then bgkept.py
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$P/harness/bin/fasth3-cpu
TOOLS=$P/t1622/tools
BGKEPT=/home/smarton/chat-run/bgkept.py
FIRSTPIC=/home/smarton/fasth3/data/t1622/frames/ex4-first-z768x1344.png
for j in $R/$LABEL-*.json; do
  [ -e "$j" ] || continue
  n=$(basename $j .json)
  [ -e $D/FETCHED-$n ] || continue
  [ $STOP = 0 ] || exit 7
  if [ ! -s $Q/clips/$n-raw.mp4 ] || [ ! -e $D/EXPORTED-$n ]; then
    env CANVAS=768x1344 "$CPU" "$PY" -I "$TOOLS/export1622.py" export $R/frames/$n.yuv "$FIRSTPIC" $Q/clips --arms raw > $D/export-$n.log 2>&1 && touch $D/EXPORTED-$n ||
      { say "raw export of $n failed: $(tail -n 1 $D/export-$n.log | cut -c1-200)"; continue; }
  fi
  if [ ! -s $Q/kept/$n.json ]; then
    "$CPU" "$PY" -I "$BGKEPT" $Q/clips/$n-raw.mp4 > $Q/kept/$n.json.tmp 2> $D/kept-$n.log && mv -f $Q/kept/$n.json.tmp $Q/kept/$n.json ||
      { say "kept share of $n failed: $(tail -n 1 $D/kept-$n.log | cut -c1-200)"; continue; }
  fi
  say "kept $n: $(tr -d '\n' < $Q/kept/$n.json | cut -c1-300)"
done
end "DONE: job $(cat $D/job.result | cut -c1-120); $(ls $Q/kept/*.json 2> /dev/null | wc -l) clips measured" 0
