#!/bin/bash
# FastH3 task 1467: the lane's device steps on a Beanfield box through tt-buddy's broker, model-free and detached:
#   CHAIN1467_LAST=<epoch> BOX1467=yyz2-d35u08 ttp detach lane1467 --idle-ok "waits on the box's broker job" -- bash tt-project/t1467/lane1467.sh
# A  one Flash job (chain1467.sh, one job more). When a job of ours ended by itself (rc 0 or 7), rows1467.sh posts
#    `ROWS lane beanfield broker` once.
# B  the spec's twin: ErosMax plan ex4fl-10-f4-eu-s44 as a `clip` job (up to 3 jobs), fetch1467.sh, then cmp1452.py
#    rows against task 1452's blx04 twin: DIR/twin-eros.txt and DIR/eros/pair.jpg.
# C  the Flash twin to its end (chain1467.sh, up to 5 jobs in all): DIR/state with its TWIN line.
# Before each step it waits (a read of the owners' files every 60 s, no ssh) until gate1467.sh says yes; no job
# starts after CHAIN1467_LAST. Each job has the checks of start1467.sh before it. Nothing here resets or changes the
# box. End: DIR/lane-state (one line) and DIR/lane.log; DIR/lane.pid while it runs. Always exit 0.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
P=tt-project/harness/bin; E=tt-project/t1467; T=/mnt/raid/smarton/fasth3-dev1452
BOX=${BOX1467:?box}; LAST=${CHAIN1467_LAST:?epoch after which no new job starts}
D=${CHAIN1467_DIR:-/home/smarton/fasth3/data/t1467/chain}
PLAN=ex4fl-10-f4-eu-s44; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; TWIN=/home/smarton/fasth3/data/t1452/twin.npz
case $BOX in yyz2-d26u02|yyz2-d35u08) ;; *) echo "BOX1467: yyz2-d26u02 or yyz2-d35u08"; exit 2 ;; esac
case $LAST in ''|*[!0-9]*) echo "CHAIN1467_LAST: an epoch"; exit 2 ;; esac
mkdir -p $D/eros || exit 2
echo $$ > $D/lane.pid; rm -f $D/lane-state
export BOX1467=$BOX CHAIN1467_LAST=$LAST CHAIN1467_DIR=$D
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
log() { echo "$(now) lane: $*" >> $D/lane.log; }
fin() { echo "$(now) $*" > $D/lane-state; log "end: $*"; rm -f $D/lane.pid; exit 0; }
quiet() { case $(date +%M) in ?7|?8|?9) return 0 ;; esac; return 1; }
waitgate() {
  while :; do
    [ "$(date +%s)" -lt "$LAST" ] || return 1
    bash $E/gate1467.sh $BOX > /dev/null 2>&1 && return 0
    sleep 60
  done
}
jobrc() { sed -n 's/.*run1467: broker job [0-9]*, rc \([0-9]*\).*/\1/p' "$1" 2> /dev/null | tail -n 1; }
rows() { [ -e $D/rows-posted ] || bash $E/rows1467.sh $BOX "$1" "$2" $D "$3" >> $D/lane.log 2>&1; }

# A: one Flash job
RCA=none
if waitgate; then
  log "A: one Flash job"
  # LANE1467_ADOPT=TAG: the Flash job TAG is already in the broker (its watcher left it): watch it, send no other
  M=$(($(cat $D/n 2> /dev/null || echo 0) + 1)); [ -z "${LANE1467_ADOPT:-}" ] || M=$((M - 1))
  CHAIN1467_ADOPT=${LANE1467_ADOPT:-} CHAIN1467_MAX=$M bash $E/chain1467.sh >> $D/lane.log 2>&1
  F=$(ls -t $D/fl*.log 2> /dev/null | head -n 1); TAG=$(basename "${F:-none}" .log); RCA=$(jobrc "${F:-/dev/null}"); RCA=${RCA:-none}
  log "A: job $TAG rc $RCA; chain: $(head -c 200 $D/state 2> /dev/null)"
  case $RCA in 0|7) rows $TAG $RCA "a HyperFlow Flash clip" ;; esac
fi

# B: the ErosMax twin of the spec
EROS="not run"; tries=0
while [ $tries -lt 3 ] && [ ! -s $D/eros/srv-$PLAN.npz ]; do
  waitgate || { EROS="$EROS (an owner's file said no until the last start time)"; break; }
  $P/ttp occupancy $BOX --step test >> $D/lane.log 2>&1 || { EROS="$EROS (occupancy: the box is held)"; break; }
  while quiet; do sleep 15; done
  tries=$((tries + 1)); TAG=e${tries}t$(TZ=America/Los_Angeles date +%H%M)
  H=$(timeout 150 $P/ttp lock --shared $BOX -- $P/ssh -o BatchMode=yes -o ConnectTimeout=45 $BOX "bash $T/bin/job1467.sh holders h$TAG" 2>&1 < /dev/null | tail -n 9 | cut -c1-200)
  echo "$H" | grep -q '^holders: none' || { EROS="$EROS (holders check: $(echo "$H" | tail -n 1))"; break; }
  bash $E/gate1467.sh $BOX > /dev/null 2>&1 || continue
  log "B: clip job $TAG goes to the broker"
  RUN1467_QUEUE_S=120 $P/ttp lock $BOX -- timeout -k 10 930 bash $E/run1467.sh clip $TAG 570 - > $D/$TAG.log 2>&1
  x=$?; RCB=$(jobrc $D/$TAG.log); RCB=${RCB:-$x}
  log "B: job $TAG rc $RCB"; EROS="job $TAG rc $RCB"
  case $RCB in
    0) rows $TAG 0 "the ErosMax twin clip"
       while quiet; do sleep 15; done
       timeout 900 $P/ttp lock --shared $BOX -- bash $E/fetch1467.sh $PLAN $D/eros > $D/fetch-eros.log 2>&1
       log "B: fetch rc $?" ;;
    7) rows $TAG 7 "the ErosMax twin clip" ;;
    *) break ;;
  esac
done
if [ -s $D/eros/srv-$PLAN.npz ]; then
  $P/fasth3-cpu $PY -I tt-project/t1452/cmp1452.py rows $TWIN $D/eros/srv-$PLAN.npz $D/eros/pair.jpg > $D/twin-eros.txt 2>&1
  EROS="$EROS; rows rc $?, $D/twin-eros.txt"
fi

# C: the Flash twin to its end
case "$(cat $D/state 2> /dev/null)" in
  *done*) ;;
  *) if waitgate; then log "C: the Flash chain"; CHAIN1467_MAX=5 bash $E/chain1467.sh >> $D/lane.log 2>&1; fi ;;
esac
fin "Flash first job rc $RCA; ErosMax twin: $EROS; Flash chain: $(head -c 300 $D/state 2> /dev/null || echo none)"
