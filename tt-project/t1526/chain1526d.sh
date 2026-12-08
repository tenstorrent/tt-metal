#!/bin/bash
# FastH3 task 1526, blx04 side: the first six jobs of t1526/chain1526.sh, run on yyz2-d35u08 through task 1467's
# lane (start1467.sh own: both owners' files, ttp occupancy, the holders read, then tt-buddy's broker under the
# exclusive `ttp lock`), one job at a time. Staged by t1526/stage1526d.sh. Started inside a worker run:
#   ttp detach chain1526d --idle-ok "waits on the yyz2-d35u08 broker" -- bash tt-project/t1526/chain1526d.sh
# Order: off-mo, on-mo, off-sc1, on-sc1; their small records come to blx04 and gain1526.py is run as chain1526.sh
# runs it (GAIN MISS ends the chain there); then ld-mo, ld-sc1; then every file of the six labels comes to
# /home/smarton/fasth3/data/t1526/out/<label>/ (blx04's layout); then after1526.sh; last chain1526d.done (line 1
# the exit code, line 2 the gate's verdict) and the line CHAIN1526D DONE in chain1526d.log.
# A job: `BOX1467=yyz2-d35u08 bash t1467/start1467.sh own TAG 570 t1526/d-<arm>.sh` (570 s, never more). Its end
# is read from $TTP_RUN_DIR/devTAG.rc. rc 0 done; 7 stopped on time: sent again under a new tag (4 sends a job at
# most; clips that exist are skipped); not started (start1467.sh says 1, 4 or 75; the sender says 75 or 96): wait a
# minute and try again under a new tag, 40 minutes of such waits a job at most; anything else: the job's last 20
# log lines and its first error line go to chain1526d.log and the chain stops.
# State: chain1526d.state. `try ARM K TAG RUNDIR` is written before a tag is used and `end ARM K TAG RC SENT`
# after; a relaunch finds a try without an end and adopts it (the rc file, else `ttp detach --check`, else one
# read of the lane's folder on the box), so no job is sent twice. A tag is never used twice.
# Stop: TERM to this script. It ends its own children by pid (an rsync or ssh of its own), sends nothing more and
# leaves a job that is in the broker to end by itself (the lane ends it at its limit). No reset, no kill by name.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; D=$P/t1526; E=$P/t1467
A=yyz2-d35u08; T=/mnt/raid/smarton/fasth3-dev1452; DATA=/home/smarton/fasth3/data/t1526
N=chain1526d; LOG=$D/$N.log; ST=$D/$N.state; DONE=$D/$N.done; PRE=$D/$N.jobs.done
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
TTP=$P/harness/bin/ttp; SSH="$P/harness/bin/ssh -o BatchMode=yes -o ConnectTimeout=15"
BUDGET=570; MAXSEND=4; MAXWAIT=2400
ARMS="off-mo on-mo off-sc1 on-sc1 ld-mo ld-sc1"
label() { case $1 in off-*) echo flashoff-${1#off-} ;; on-*) echo flashon-${1#on-} ;; ld-*) echo flashld-${1#ld-} ;; esac; }
cd $R || exit 1
say() { echo "$N $(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S PST'): $*" | tee -a $LOG; }
[ -n "${TTP_RUN_DIR:-}" ] || { echo "$N: run it inside a worker run (TTP_RUN_DIR), with ttp detach"; exit 2; }
# one driver at a time
if [ -s $D/$N.pid ] && p=$(cat $D/$N.pid) && [ "$p" != $$ ] && grep -qa "$N.sh" /proc/$p/cmdline 2> /dev/null; then
  echo "$N: runs already, pid $p"; exit 2
fi
if [ -s $DONE ] && [ "$(sed -n 1p $DONE)" = 0 ]; then echo "$N: done before ($(sed -n 2p $DONE))"; exit 0; fi
echo $$ > $D/$N.pid
rm -f $DONE
STOPPED=0; CPID=; GAIN=-; FIN=0
trap 'STOPPED=1; [ -n "$CPID" ] && kill -TERM $CPID 2> /dev/null' TERM INT HUP
nap() { sleep "$1" & wait $! 2> /dev/null; }
halt() { [ $STOPPED = 1 ]; }
st() { echo "$*" >> $ST; }
finish() {  # RC WHY: the end of the chain, whatever the way
  FIN=1
  printf '%s\n%s\n' "$1" "$GAIN" > $DONE
  if [ "$1" = 0 ]; then say "$2"; echo "CHAIN1526D DONE" >> $LOG; else say "CHAIN1526D STOPPED rc $1: $2"; fi
  rm -f $D/$N.pid
  exit "$1"
}
trap '[ $FIN = 1 ] || { printf "75\n%s\n" "$GAIN" > $DONE; say "CHAIN1526D STOPPED rc 75: ended from outside"; rm -f $D/$N.pid; }' EXIT
# wait while the minute ends in 7, 8 or 9, or a call of $1 seconds would run into such a minute
gap() {
  local m s
  while m=$(date +%M); s=$(date +%S); case $m in ?7|?8|?9) true ;; *) [ $(( (10#$m % 10) * 60 + 10#$s + $1 )) -gt 418 ] ;; esac; do halt && return 1; nap 15; done
}
own() { "$@" & CPID=$!; local c=0; wait $CPID; c=$?; CPID=; return $c; }   # a child of ours, ended by pid on a stop
box() {  # box SECONDS 'command for the box'
  gap $(($1 + 35)) || return 75
  own $TTP lock --shared --timeout 30 $A -- timeout $1 $SSH $A "$2" < /dev/null
}
pull() {  # pull RSYNC-OPTIONS... : one slice of at most 280 s from the box's out/t1526/ to blx04's out/
  local n
  gap 100 || return 75
  n=$(( 418 - (10#$(date +%M) % 10) * 60 - 10#$(date +%S) - 35 )); [ $n -gt 280 ] && n=280
  [ $n -ge 30 ] || return 75
  own $TTP lock --shared --timeout 30 $A -- timeout $n rsync -a --partial-dir=.rsync-part -m -e "$SSH" \
    --exclude=home/ "$@" $A:$T/out/t1526/ $DATA/out/ < /dev/null
}
agent() { grep -aqE 'signing failed|agent refused' "$1" 2> /dev/null; }
tell() {  # TAG RUNDIR: the failed job's last 20 log lines and its first error line, to the chain's log
  local f=$2/dev$1.log
  { echo "---- $1: the last 20 lines of $f"; tail -n 20 $f 2> /dev/null | cut -c1-300
    echo "---- $1: the first error line"
    grep -anE -m1 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|T1205_INPUT|T1205_PYTEST_FAIL|refus|not started' $f 2> /dev/null | cut -c1-300
    echo "----"; } >> $LOG
}
watch() {  # TAG RUNDIR: wait for the detached sender's end; RC is its exit code. 1: a stop was asked
  local f=$2/dev$1.rc lim=$(( $(date +%s) + 300 + BUDGET + 300 )) c
  while [ ! -s $f ]; do
    halt && return 1
    if [ $(date +%s) -gt $lim ]; then
      $TTP detach --check $f > /dev/null 2>&1; c=$?
      { [ $c = 1 ] && [ $(date +%s) -le $((lim + 180)) ]; } || { RC=97; return 0; }
    fi
    nap 20
  done
  sleep 1; RC=$(head -c 8 $f | tr -dc 0-9); [ -n "$RC" ] || RC=97
}
lane() {  # TAG: what the lane on the box holds of the tag. RC: the job's rc, 96 never sent, 97 no answer
  local out lim=$(( $(date +%s) + 300 + BUDGET + 300 ))
  while :; do
    halt && return 1
    out=$(box 30 "d=$T/jobs/_run/$1; if [ ! -d \$d ]; then echo LANE1526 none; elif [ -s \$d/rc ]; then echo LANE1526 rc \$(head -c 8 \$d/rc | tr -dc 0-9); else echo LANE1526 open; fi" 2>&1)
    case $(echo "$out" | grep -a '^LANE1526' | tail -1) in
      'LANE1526 none') RC=96; return 0 ;;
      'LANE1526 rc '*) RC=$(echo "$out" | grep -a '^LANE1526 rc' | tail -1 | cut -d' ' -f3); [ -n "$RC" ] || RC=97; return 0 ;;
    esac
    echo "$out" | grep -aqE 'signing failed|agent refused' && { RC=95; return 0; }
    [ $(date +%s) -le $lim ] || { RC=97; return 0; }
    nap 60
  done
}
job() {  # ARM IDX: run one arm to its end. 0 done; else the chain ends (finish is called here)
  local arm=$1 idx=$2 k tag run sends waited=0 t0 last out c sent
  grep -q "^ok $arm\$" $ST 2> /dev/null && { say "$arm: done before"; return 0; }
  while :; do
    c=
    halt && finish 75 "a stop was asked before $arm"
    sends=$(grep -c "^end $arm .* 1\$" $ST)
    last=$(grep "^try $arm " $ST | tail -1)
    if [ -n "$last" ] && ! grep -q "^end $arm $(echo "$last" | cut -d' ' -f3) " $ST; then
      # a tag of an earlier launch (or of this one) with no end yet: adopt it, send nothing
      k=$(echo "$last" | cut -d' ' -f3); tag=$(echo "$last" | cut -d' ' -f4); run=$(echo "$last" | cut -d' ' -f5)
      say "$arm: adopts $tag (try $k, run folder $run)"
      if [ ! -s $run/dev$tag.rc ]; then
        $TTP detach --check $run/dev$tag.rc > /dev/null 2>&1; c=$?
        if [ $c != 1 ]; then
          lane $tag || finish 75 "a stop was asked while $arm ($tag) was read on the box"
          [ $RC != 95 ] || finish 5 "the ssh agent is locked (signing failed or agent refused): unlock it and start the chain again"
          [ $RC != 97 ] || finish 6 "$arm ($tag): the lane on the box gives no result for the adopted tag"
          sent=1; [ $RC = 96 ] && sent=0
          st "end $arm $k $tag $RC $sent"; say "$arm: $tag, read on the box: rc $RC"
          c=adopted
        fi
      fi
    else
      [ "$sends" -lt $MAXSEND ] || finish 6 "$arm: $MAXSEND sends ended on time (rc 7) and the plan is not whole"
      k=$(( $(grep -c "^try $arm " $ST) + 1 )); tag=d26${SERIES}${idx}s$k; run=$TTP_RUN_DIR
      st "try $arm $k $tag $run"
      t0=$(date +%s)
      out=$(BOX1467=$A bash $E/start1467.sh own $tag $BUDGET t1526/d-$arm.sh 2>&1 < /dev/null); c=$?
      echo "$out" | tail -n 12 | cut -c1-240 >> $LOG
      if [ $c != 0 ]; then
        st "end $arm $k $tag $c 0"
        echo "$out" | grep -aqE 'signing failed|agent refused' && finish 5 "the ssh agent is locked (signing failed or agent refused): unlock it and start the chain again"
        case $c in
          1|4|75) waited=$((waited + $(date +%s) - t0 + 60))
            [ $waited -le $MAXWAIT ] || finish 6 "$arm: not started in 40 minutes of tries (start1467.sh rc $c: 1 an owner says no, 4 chips held or no answer, 75 the box is held)"
            say "$arm: not started (start1467.sh rc $c); again in a minute ($waited s of $MAXWAIT waited)"; nap 60; continue ;;
          *) finish 6 "$arm: start1467.sh rc $c: $(echo "$out" | tail -n 1 | cut -c1-200)" ;;
        esac
      fi
      say "$arm: sent as $tag (send $((sends + 1)) of $MAXSEND at most)"
      c=sent
    fi
    if [ "$c" != adopted ]; then
      t0=${t0:-$(date +%s)}
      watch $tag $run || finish 75 "a stop was asked while $arm ($tag) runs; the job ends by itself on the box, a relaunch adopts it"
      sent=1; [ $RC = 96 ] && sent=0
      # ttp lock's own 75 (the box's lock is busy): run1467.sh never ran, nothing was sent
      [ $RC = 75 ] && ! grep -aq '^run1467' $run/dev$tag.log 2> /dev/null && sent=0
      st "end $arm $k $tag $RC $sent"
      say "$arm: $tag rc $RC: $(grep -aE 'arm1526d .*(DONE|STOPPED|FAILED)|job1467 .*(DONE|STOPPED|FAILED|signal|not started|cancelled|queue)|run1467: ' $run/dev$tag.log 2> /dev/null | tail -n 2 | cut -c1-220 | tr '\n' ' ')"
    fi
    case $RC in
      0) st "ok $arm"; return 0 ;;
      7) say "$arm: stopped on time; it is sent again, the clips that exist are skipped" ;;
      75|96) waited=$((waited + 60 + ($(date +%s) - ${t0:-$(date +%s)})))
        [ $waited -le $MAXWAIT ] || { tell $tag $run; finish 6 "$arm: not run in 40 minutes of tries (rc $RC: the box or the lane's lock is held)"; }
        say "$arm: not run (rc $RC); again in a minute ($waited s of $MAXWAIT waited)"; nap 60 ;;
      *) tell $tag $run; finish 6 "$arm ($tag): rc $RC; its last log lines are above" ;;
    esac
    t0=
  done
}
# ---- start
touch $ST
SERIES=$(grep '^series ' $ST | tail -1 | cut -d' ' -f2)
if [ -z "$SERIES" ]; then
  # a fresh chain: the label folders on blx04 must not hold clips of another chain (chain1526.sh writes the same)
  for a in $ARMS; do
    l=$(label $a)
    [ -z "$(ls $DATA/out/$l/$l-*.json 2> /dev/null | head -1)" ] || { rm -f $D/$N.pid; FIN=1; echo "$N: $DATA/out/$l holds clips already (blx04's chain1526.sh?): not started" | tee -a $LOG; exit 3; }
  done
  SERIES=$(date -u +%d%H%M); st "series $SERIES"
fi
case $SERIES in ''|*[!0-9]*) FIN=1; echo "$N: bad series in $ST"; exit 2 ;; esac
say "start: series $SERIES, run folder $TTP_RUN_DIR, pid $$"
p=$(cat $D/chain1526.pid 2> /dev/null)
[ -n "$p" ] && grep -qa 'chain1526.sh' /proc/$p/cmdline 2> /dev/null && say "WARNING: blx04's chain1526.sh runs (pid $p); it writes the same label folders and GAIN.txt if it reaches these six jobs"
GAIN=$(grep '^gate ' $ST | tail -1 | cut -d' ' -f2-); [ -n "$GAIN" ] || GAIN=-
i=0
for a in off-mo on-mo off-sc1 on-sc1; do i=$((i + 1)); job $a $i; done
# ---- the gate: the four jobs' small records, then gain1526.py as chain1526.sh runs it
cpu() { T1526_ROOT=$DATA PYTHONDONTWRITEBYTECODE=1 $P/harness/bin/fasth3-cpu $PY "$@" >> $LOG 2>&1; }
if [ "$GAIN" = - ] || [ ! -s $DATA/GAIN.txt ]; then
  mkdir -p $DATA/out; ok=0
  for t in 1 2 3 4 5 6 7 8; do
    halt && finish 75 "a stop was asked at the gate's fetch"
    pull --exclude=frames/ --exclude=noise/ --include='*/' --include='*.json' --include='*.jsonl' --include=load.txt \
      --include=run.log --include=run.last.log --include=done --include=stopped --exclude='*' > $D/$N.rsync.log 2>&1; c=$?
    [ $c = 0 ] && { ok=1; break; }
    agent $D/$N.rsync.log && finish 5 "the ssh agent is locked (signing failed or agent refused): unlock it and start the chain again"
    say "gate fetch: rsync rc $c ($(tail -n 1 $D/$N.rsync.log | cut -c1-160)); again"; nap 30
  done
  [ $ok = 1 ] || finish 6 "the gate's records did not come from the box in 8 tries"
  for a in off-mo on-mo off-sc1 on-sc1; do
    l=$(label $a); n=$(ls $DATA/out/$l/$l-*.json 2> /dev/null | wc -l)
    [ "$n" -ge 3 ] || finish 6 "the gate: $DATA/out/$l holds $n clip records, not the plan's"
  done
  rm -f $DATA/GAIN.txt
  cpu $D/gain1526.py || true
  GAIN=$(grep -E '^GAIN (PASS|MISS)$' $DATA/GAIN.txt 2> /dev/null | tail -1); [ -n "$GAIN" ] || GAIN="GAIN MISS"
  st "gate $GAIN"
fi
say "the gate: $GAIN ($DATA/GAIN.txt)"
[ "$GAIN" = "GAIN PASS" ] || finish 0 "the gate says $GAIN: the chain ends here, no DENSE2 job, no full fetch"
for a in ld-mo ld-sc1; do i=$((i + 1)); job $a $i; done
# ---- every file of the six labels, in slices; a cut file goes on where it stopped (.rsync-part)
SIZE=$(box 30 "du -sh --exclude=home $T/out/t1526 | cut -f1; du -sb --exclude=home $T/out/t1526 | cut -f1" 2> /dev/null | tr '\n' ' ')
say "the full fetch starts: on the box $SIZE (size, bytes) under $T/out/t1526"
same=0; before=-1
while ! grep -q '^fetched all$' $ST; do
  halt && finish 75 "a stop was asked in the full fetch; a relaunch goes on where it stopped"
  pull > $D/$N.rsync.log 2>&1; c=$?
  [ $c = 0 ] && break
  agent $D/$N.rsync.log && finish 5 "the ssh agent is locked (signing failed or agent refused): unlock it and start the chain again"
  now=$(du -sb $DATA/out 2> /dev/null | cut -f1)
  now=${now:-0}
  if [ "$now" = "$before" ]; then same=$((same + 1)); else same=0; fi
  before=$now
  [ $same -lt 8 ] || finish 6 "the full fetch: 8 slices in a row brought nothing (rsync rc $c: $(tail -n 1 $D/$N.rsync.log | cut -c1-160))"
  say "full fetch: slice rc $c, $((now / 1048576)) MB on blx04 so far"
  [ $c = 124 ] || nap 30
done
say "the full fetch is whole: $(du -sh $DATA/out | cut -f1) under $DATA/out"
st "fetched all"
# ---- the scoring, then the end
printf '0\n%s\n' "$GAIN" > $PRE
own env AFTER1526_DONE=$PRE bash $D/after1526.sh >> $LOG 2>&1; c=$?
halt && finish 75 "a stop was asked in after1526.sh"
[ $c = 0 ] || finish $c "after1526.sh ended rc $c"
finish 0 "all six jobs, the gate ($GAIN), the fetch and after1526.sh are done"
