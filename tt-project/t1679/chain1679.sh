#!/bin/bash
# chain1679.sh <commit>: FastH3 task 1679. Stages the ltx-rt tip on yyz2-d30u08 and runs at most 3 device jobs there,
# each under `ttp lock yyz2-d30u08`, each at most 570 s: arm tables (every rung's tables bound, free DRAM after each,
# then the tree's walk from the top with all tables resident), then arm up (the rungs left, from the bottom), then,
# with a job left, arm walk (the tree's own walk). The small result files come home after each job.
# Last line: CHAIN1679 DONE: ... or CHAIN1679 FAILED: <step>. Launched with `ttp detach`; a relaunch adopts the state file.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; H=$P/t1679; TTP=$P/harness/bin/ttp; G=/home/smarton/fasth3/tt-metal
BOX=yyz2-d30u08; LOCK=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
D=/home/smarton/fasth3/data/t1679; ST=$D/chain/state; DONE=$D/chain/done; MAXJOBS=3
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a --partial --timeout=120 --max-size=20m --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }

# --- _job <box> <lane> <tag> <budget> <arm>: the job itself, run under the lock by the chain below
if [ "${1:-}" = _job ]; then
  shift; BOX=$1; T=$2; TAG=$3; shift 2
  up=; for _ in $(seq 8); do if $SSH $BOX true; then up=1; break; fi; sleep 15; done
  [ -n "$up" ] || { echo "chain1679 _job: no ssh route to $BOX in 8 tries; the job was not started"; exit 75; }
  ASKED=; trap 'ASKED=1' TERM HUP INT
  $SSH -o ServerAliveInterval=30 $BOX $T/bin/job1679.sh run "$@" &
  JP=$!; wait $JP; rc=$?
  if [ -n "$ASKED" ]; then
    trap '' TERM HUP INT
    echo "chain1679 _job: asked to stop; telling the box job $TAG to stop"
    ssh -o BatchMode=yes -o ConnectTimeout=6 $BOX "$T/bin/job1679.sh stop $TAG"
    wait $JP
    for _ in $(seq 42); do $SSH $BOX "flock -n $T/job.lock true" && break; sleep 15; done
    exit 75
  fi
  if [ $rc = 255 ]; then
    for _ in $(seq 42); do sleep 15; $SSH $BOX "flock -n $T/job.lock true" && break; done
  fi
  exit $rc
fi

[ $# = 1 ] || { echo "usage: chain1679.sh <commit>"; exit 2; }
C=$(git -C $G rev-parse --verify --quiet "$1^{commit}") || { echo "CHAIN1679 FAILED: no commit $1"; exit 2; }
mkdir -p $D/chain $D/out; rm -f $DONE
STEP=start; SAID=
trap 'rc=$?; [ -n "$SAID" ] || echo "CHAIN1679 FAILED: $STEP (stopped, rc $rc)"; echo $rc > $DONE' EXIT
trap 'exit 143' TERM; trap 'exit 130' INT; trap 'exit 129' HUP
touch $ST
fail() { SAID=1; echo "CHAIN1679 FAILED: $*"; exit 1; }
if grep -q '^commit ' $ST; then
  [ "$(grep -m1 '^commit ' $ST)" = "commit $C" ] || fail "the state file $ST names another commit"
else echo "commit $C" >> $ST; fi

wait_free() {  # the box answers, nobody holds its lock and no stream holds it; 75 = busy, keep waiting
  local what=$1 i odd=0 rc
  for i in $(seq 600); do
    if ! ssh -o BatchMode=yes -o ConnectTimeout=10 $BOX true 2> /dev/null; then
      [ $((i % 10)) = 1 ] && say "$what: no ssh route to $BOX yet (a route question, the box is not marked down)"
      sleep 60; continue
    fi
    $TTP lock --probe $LOCK > $D/chain/probe.out 2>&1; rc=$?
    if [ $rc = 0 ]; then
      $TTP occupancy $BOX --step test > $D/chain/occupancy.out 2>&1; rc=$?
      [ $rc = 0 ] && return 0
    fi
    if [ $rc != 75 ]; then
      odd=$((odd + 1)); say "$what: the lock probe or occupancy check gave rc $rc ($odd of 5)"
      [ $odd -ge 5 ] && return 90
    elif [ $((i % 10)) = 1 ]; then say "$what: $BOX is held, waiting"; fi
    sleep 60
  done
  return 91
}
locked() {  # locked <name> <command...>: the command under the box's lock, its output in $D/chain/<name>.log
  local name=$1 i rc; shift
  for i in $(seq 120); do
    wait_free $name || return $?
    $TTP lock --timeout 20 $LOCK -- "$@" >> $D/chain/$name.log 2>&1; rc=$?
    [ $rc = 75 ] || return $rc
    sleep 60
  done
  return 91
}
rs() {  # rs <what> <rsync args>
  local what=$1 i; shift
  for i in $(seq 30); do
    "${RS[@]}" "$@" >> $D/chain/fetch.log 2>&1 && return 0
    sleep 15
  done
  say "fetch $what: rsync failed 30 times (see $D/chain/fetch.log)"; return 1
}
fetch() {  # fetch <arm>: the small result files and the job logs' marked lines
  local a=$1
  mkdir -p $D/out/$a
  rs $a --include=arm.json --include=done --include=stopped --include=setup.jsonl --include=rungs.jsonl --exclude='*' \
    $BOX:$T/out/t1679/$a/ $D/out/$a/ || return 1
  $SSH $BOX "nice -n 19 grep -ahE 'T1679 |job1679 |Out of Memory|DRAM' $T/jobs/1679-$a-*/run.log | cut -c1-400 | tail -n 400" \
    > $D/out/$a/log-lines.txt 2>> $D/chain/fetch.log || say "fetch $a: the log lines did not come"
  return 0
}
step_done() { grep -q "^$1 rc=0\$" $ST; }
tail_log() { [ -n "${1:-}" ] && tail -n 20 $1 2> /dev/null | cut -c1-300; }
started() { grep -cE '^(walk|tables|up)-[0-9]+ rc=' $ST; }
failed_rung() {  # prints the done file's `failed` field when a rung failed, else nothing
  python3 - "$1" << 'PY'
import json, sys
try:
    f = json.load(open(sys.argv[1])).get("failed")
except Exception:
    f = None
if f:
    print(json.dumps(f)[:300])
PY
}

# --- stage
STEP=stage
if ! step_done stage; then
  locked stage bash $H/stage1679.sh $C; rc=$?
  if [ $rc != 0 ] || ! grep -q "^STAGE1679 OK ${C:0:12}\$" $D/chain/stage.log; then
    say "stage rc=$rc; its last lines:"; tail_log $D/chain/stage.log; fail "stage rc=$rc"
  fi
  echo "stage rc=0" >> $ST; say "stage: $(tail -n 1 $D/chain/stage.log)"
fi

# --- the jobs
while :; do
  n=$(started)
  for a in tables up walk; do [ -s $D/out/$a/done ] || break; a=; done
  if [ -z "$a" ]; then SAID=1; echo "CHAIN1679 DONE: all three arms have their done file after $n jobs"; exit 0; fi
  F=$(failed_rung $D/out/tables/done); [ -n "$F" ] || F=$(failed_rung $D/out/up/done)
  if [ -n "$F" ]; then SAID=1; echo "CHAIN1679 DONE: a rung failed after $n jobs: $F"; exit 0; fi
  if [ "$n" -ge $MAXJOBS ]; then SAID=1; echo "CHAIN1679 DONE: $n jobs used, arm $a has no done file"; exit 0; fi
  tag=$a-$((n + 1)); STEP="job $tag"; LASTLOG=$D/chain/$tag.log
  rc=76
  for try in 1 2 3; do
    say "job $tag starts (try $try)"
    locked $tag bash $H/chain1679.sh _job $BOX $T $tag 570 $a; rc=$?
    [ $rc = 76 ] || break
    say "job $tag: Quad's soak had not handed the box over; nothing was opened"; sleep 120
  done
  case $rc in
    75|76|90|91) say "job $tag was not started (rc $rc); its last lines:"; tail_log $LASTLOG; fail "job $tag not started, rc $rc" ;;
  esac
  echo "$tag rc=$rc" >> $ST
  fetch $a || say "fetch $a: the small files did not come"
  say "job $tag rc=$rc; done: $(head -c 400 $D/out/$a/done 2> /dev/null | tr '\n' ' '); stopped: $(head -c 200 $D/out/$a/stopped 2> /dev/null | tr '\n' ' ')"
  $TTP progress report result --key job-$tag "rc=$rc $(head -c 200 $D/out/$a/done 2> /dev/null | tr '\n' ' ')" > /dev/null 2>&1 || true
  case $rc in
    0|7|255) ;;
    *) say "job $tag rc=$rc; its last lines:"; tail_log $LASTLOG; fail "job $tag rc=$rc" ;;
  esac
done
