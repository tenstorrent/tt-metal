#!/bin/bash
# t924, project host, detached: stage both lanes (stage924.sh, no lock), then the device jobs of the Sol-H3-VAE
# decode stage, each under its lane's lock (ttp lock) and inside job924.sh's budget of 570 s. Made from t1675/chain1675.sh.
#   flow A (PCC and pictures): job arms lcs on yyz2-c21u08; when its lock wait passes 15 min it moves to yyz2-d30u08
#   flow B (seconds):          job arms lt on yyz2-d30u08
# A job that stopped on time (rc 7) goes again with the same arms (finished stages are skipped): A at most 3 jobs,
# B at most 2, and never more than 6 device opens in all (file started). No reset, no chip write, nothing lands.
# Always ends by writing $D/END. Start: ttp detach chain924b --idle-ok "waits on the lane locks" -- bash tt-project/t924/chain924b.sh
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; H=$P/t924
D=/home/smarton/fasth3/data/t924/chain
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
TTP=$(command -v ttp || echo $P/harness/bin/ttp)
say() { echo "[chain924] $(TZ=America/Toronto date '+%H:%M:%S %Z') $*"; }
STOP=0
trap 'STOP=1' TERM INT HUP
nap() { sleep $1 & wait $!; }
lane() { A=yyz2-$1; LK=yyz2-$1; F=/mnt/raid/smarton/fasth3-$1; L=/home/smarton/fasth3/data/t924/lane-yyz2-$1; }

if [ "${1:-}" = _job ]; then  # _job <lane> <tag> <budget s> <arms>, under the lane's lock: one ssh that runs the job body
  lane $2; tag=$3; bud=$4; arms=$5
  timeout -s TERM -k 5 $((bud + 420)) $SSH -o ServerAliveInterval=30 $A $F/bin/job924.sh $tag $bud $arms < /dev/null &
  sp=$!; told=0
  while kill -0 $sp 2> /dev/null; do
    if [ $STOP = 1 ] && [ $told = 0 ]; then
      told=1; say "stop asked: the job body is told on the box"
      timeout 25 $SSH $A $F/bin/job924.sh --stop $tag < /dev/null
    fi
    nap 1
  done
  wait $sp; r=$?
  case $r in 255|124|137|143)  # the ssh ended, not the job: wait for the body, then take its own result
    n=0
    until timeout 25 $SSH $A "flock -n $F/job.lock true" < /dev/null; do n=$((n + 1)); [ $n -lt 80 ] || break; nap 10; done
    rr=$(timeout 25 $SSH $A "sed -n 's/^rc=\([0-9]*\).*/\1/p' $F/jobs/$tag/result 2> /dev/null" < /dev/null)
    [ -z "$rr" ] || { say "the job's own result file says rc $rr"; r=$rr; } ;;
  esac
  exit $r
fi

mkdir -p $D || exit 3
rm -f $D/END; : >> $D/started; : >> $D/results.txt

reach() {  # waits for the route with no lock held, a read-only test once a minute; returns 7 on a stop
  local told=0
  while ! timeout 30 $SSH $A true < /dev/null > /dev/null 2>&1; do
    [ $STOP = 0 ] || return 7
    [ $told = 1 ] || { told=1; say "the route to $A is down: waiting for it, no lock held"; }
    nap 60
  done
  return 0
}
back() {  # the small result files of this lane
  local i
  mkdir -p $L
  for i in 1 2 3; do
    nice -n 19 rsync -azR --timeout=120 --max-size=50m -e "$SSH" --exclude '*.tmp*' --exclude 'frames/' --exclude 'noise/' \
      --exclude '*.npy' --exclude '*.mp4' --exclude '*.yuv' --exclude '*.pt' --exclude '*.wav' \
      "$A:$F/./out/t924[lv]" ":$F/./jobs/t924-*" $L/ > $D/rsync-$A.log 2>&1 && return 0
    nap 20
  done
  say "results of $A not all copied back: $(tail -n 1 $D/rsync-$A.log | cut -c1-160)"; return 1
}
run() {  # run <lane> <tag> <budget s> <arms> [lock timeout s]; 99: the lock wait timed out and nothing ran
  local ln=$1 tag=$2 lt=${5:-} try=0 r lp told log
  lane $ln
  if [ -s $D/done-$tag ]; then say "$tag was sent already: $(cat $D/done-$tag)"; return "$(sed -n 's/^rc=\([0-9]*\).*/\1/p' $D/done-$tag)"; fi
  while :; do
    try=$((try + 1))
    [ $STOP = 0 ] || return 7
    [ "$(wc -l < $D/started)" -lt 6 ] || { say "$tag: 6 device jobs were started, none more"; return 8; }
    reach || return 7
    if ! $TTP occupancy $A --step test > $D/occupancy-$ln.txt 2>&1; then
      say "$A is occupied ($(head -n 1 $D/occupancy-$ln.txt | cut -c1-120)): next look in 5 min"
      [ $try -lt 30 ] || return 75
      nap 300; continue
    fi
    log=$D/job-$tag.$ln.try$try.log
    say "$tag try $try: waiting for the lock $LK${lt:+ (at most $lt s)}"
    $TTP lock --step test ${lt:+--timeout $lt} $LK -- $H/chain924b.sh _job $ln $tag $3 $4 > $log 2>&1 &
    lp=$!; told=0
    while kill -0 $lp 2> /dev/null; do
      if [ $STOP = 1 ] && [ $told = 0 ]; then told=1; kill -TERM $lp 2> /dev/null; fi
      nap 2
    done
    wait $lp; r=$?
    if [ $r = 75 ] && [ -n "$lt" ] && ! grep -aq 'job924 ' $log; then
      say "$tag: the lock $LK stayed busy for $lt s: $(tail -n 1 $log | cut -c1-160)"; return 99
    fi
    ! grep -aq 'job924 .*start arm' $log || echo "$tag $ln try$try $(date +%s)" >> $D/started
    reach && back
    say "$tag try $try on $A: rc $r; $(grep -aE 'job924 .*(DONE|STOPPED|FAILED|SOAK|not started|another FastH3|missing|pcc stage only)' $log | tail -n 5 | cut -c1-200 | tr '\n' ';')"
    echo "$tag lane=$ln try=$try rc=$r at=$(date +%s)" >> $D/results.txt
    case $r in
    75|76)  # busy, or Quad's soak did not hand over: nothing was opened, so the same job is sent again
      if [ ! -s $L/jobs/$tag/arms.txt ] && [ $try -lt 30 ] && [ $STOP = 0 ]; then nap 120; continue; fi ;;
    esac
    echo "rc=$r try=$try lane=$ln at=$(date +%s)" > $D/done-$tag
    return $r
  done
}
flowA() {
  local ln=c21u08 lt=900 r=3 n=1
  [ ! -s $D/A.lane ] || ln=$(cat $D/A.lane)   # a chain started again keeps the lane it moved to
  [ -e $D/staged-$ln ] || { ln=d30u08; say "flow A: yyz2-c21u08 is not staged: it runs on yyz2-d30u08"; }
  [ -e $D/staged-$ln ] || { echo "lane=none rc=3 jobs=0" > $D/A.end; return 3; }
  [ $ln = c21u08 ] || lt=
  while [ $n -le 3 ]; do
    run $ln t924-a$n 570 lcs $lt; r=$?
    if [ $r = 99 ]; then
      [ -e $D/staged-d30u08 ] || { r=75; break; }
      say "flow A moves to yyz2-d30u08"; ln=d30u08; lt=; echo $ln > $D/A.lane; continue
    fi
    [ $r = 7 ] && [ $STOP = 0 ] || break
    n=$((n + 1))
  done
  echo "lane=$ln rc=$r jobs=$n" > $D/A.end
  return $r
}
flowB() {
  local r=3 n=1
  [ -e $D/staged-d30u08 ] || { echo "lane=none rc=3 jobs=0" > $D/B.end; return 3; }
  while [ $n -le 2 ]; do
    run d30u08 t924-b$n 570 lt; r=$?
    [ $r = 7 ] && [ $STOP = 0 ] || break
    n=$((n + 1))
  done
  echo "lane=d30u08 rc=$r jobs=$n" > $D/B.end
  return $r
}
fetch() {  # the frames of both decoders from flow A's lane for the look files (about 2.3 GB), outside any lock
  local i
  mkdir -p $L/look
  for i in 1 2 3 4 5 6; do
    [ $STOP = 0 ] || return 7
    reach || return 7
    nice -n 19 rsync -a -m --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" \
      --include '*/' --include '*-ex4s-n243-f6-t-s4[24].yuv' --include 's4[24].npy' --exclude '*' \
      "$A:$F/out/t924l" ":$F/out/t924v" $L/look/ > $D/fetch.log 2>&1 && return 0
    nap 20
  done
  say "frames of $A not all fetched: $(tail -n 1 $D/fetch.log | cut -c1-160)"; return 1
}

pids=()
for x in c21u08 d30u08; do
  [ -e $D/staged-$x ] || { $H/stage924.sh $x > $D/stage-$x.log 2>&1 & pids+=($!); }
done
for p in ${pids[@]+"${pids[@]}"}; do
  while kill -0 $p 2> /dev/null; do [ $STOP = 0 ] || kill -TERM $p 2> /dev/null; nap 5; done
done
for x in c21u08 d30u08; do
  [ -e $D/staged-$x ] && continue
  if grep -q "STAGE924 OK $x" $D/stage-$x.log; then touch $D/staged-$x; say "staged yyz2-$x"
  else say "staging of yyz2-$x failed: $(tail -n 1 $D/stage-$x.log | cut -c1-200)"; fi
done

ra=7; rb=7; rf=-
if [ $STOP = 0 ]; then
  ( trap 'STOP=1' TERM INT HUP; flowA ) &
  ap=$!
  flowB; rb=$?
  told=0
  while kill -0 $ap 2> /dev/null; do
    if [ $STOP = 1 ] && [ $told = 0 ]; then told=1; kill -TERM $ap 2> /dev/null; fi
    nap 2
  done
  wait $ap; ra=$?
  ln=$(sed -n 's/^lane=\([a-z0-9]*\) .*/\1/p' $D/A.end 2> /dev/null)
  case $ln in c21u08|d30u08) lane $ln; fetch; rf=$? ;; esac
fi
{
  echo "end=$(date +%s) stop=$STOP flowA=$ra flowB=$rb fetch=$rf started=$(wc -l < $D/started)"
  cat $D/A.end $D/B.end $D/results.txt 2> /dev/null
} > $D/END.tmp
mv $D/END.tmp $D/END
say "END: $(head -n 1 $D/END)"
