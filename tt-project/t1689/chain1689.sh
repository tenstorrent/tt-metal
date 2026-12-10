#!/bin/bash
# Task 1689's chain: the helpers of chain1682.sh; the jobs and their options come from plan1689.py (at most 2 device jobs).
# chain1689.sh <commit>: FastH3 task 1689. Stages the ltx-rt commit on yyz2-d30u08 and runs at most 2 device jobs there,
# each under `ttp lock yyz2-d30u08`, each at most 570 s: arm TOP (69 tables bound, every warm stage skipped, then one
# clip on the top rung 326,656), then, whatever TOP's rc, arm WARM (18 tables, then the prompt warm, the audio decoder
# warm and the trace capture). The small result files come home after each job; when the first job ends a `FIRST:`
# progress line is written. A job that was started is never sent again (its state line stays, whatever its rc).
# Last line: CHAIN1689 DONE: ... or CHAIN1689 FAILED: <step>. Launched with `ttp detach`; a relaunch adopts the state file.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; H=$P/t1689; TTP=$P/harness/bin/ttp; G=/home/smarton/fasth3/tt-metal
BOX=yyz2-d30u08; LOCK=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
D=/home/smarton/fasth3/data/t1689; ST=$D/chain/state; DONE=$D/chain/done; MAXJOBS=2
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a --partial --timeout=120 --max-size=20m --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }

# --- _job <box> <lane> <tag> <budget> <arm>: the job itself, run under the lock by the chain below
if [ "${1:-}" = _job ]; then
  shift; BOX=$1; T=$2; TAG=$3; shift 2
  up=; for _ in $(seq 8); do if $SSH $BOX true; then up=1; break; fi; sleep 15; done
  [ -n "$up" ] || { echo "chain1689 _job: no ssh route to $BOX in 8 tries; the job was not started"; exit 75; }
  ASKED=; trap 'ASKED=1' TERM HUP INT
  $SSH -o ServerAliveInterval=30 $BOX $T/bin/job1689.sh run "$@" &
  JP=$!; wait $JP; rc=$?
  if [ -n "$ASKED" ]; then
    trap '' TERM HUP INT
    echo "chain1689 _job: asked to stop; telling the box job $TAG to stop"
    ssh -o BatchMode=yes -o ConnectTimeout=6 $BOX "$T/bin/job1689.sh stop $TAG"
    wait $JP
    for _ in $(seq 42); do $SSH $BOX "flock -n $T/job.lock true" && break; sleep 15; done
    exit 75
  fi
  if [ $rc = 255 ]; then
    for _ in $(seq 42); do sleep 15; $SSH $BOX "flock -n $T/job.lock true" && break; done
  fi
  exit $rc
fi

[ $# = 1 ] || { echo "usage: chain1689.sh <commit>"; exit 2; }
C=$(git -C $G rev-parse --verify --quiet "$1^{commit}") || { echo "CHAIN1689 FAILED: no commit $1"; exit 2; }
mkdir -p $D/chain $D/out; rm -f $DONE
STEP=start; SAID=
trap 'rc=$?; [ -n "$SAID" ] || echo "CHAIN1689 FAILED: $STEP (stopped, rc $rc)"; echo $rc > $DONE' EXIT
trap 'exit 143' TERM; trap 'exit 130' INT; trap 'exit 129' HUP
touch $ST
fail() { SAID=1; echo "CHAIN1689 FAILED: $*"; exit 1; }
if grep -q '^commit ' $ST; then
  [ "$(grep -m1 '^commit ' $ST)" = "commit $C" ] || fail "the state file $ST names another commit"
else echo "commit $C" >> $ST; fi

wait_free() {  # the box answers and no stream holds it; 75 = busy, keep waiting. The lock is not looked at here:
  # a free look (`ttp lock --probe`) is no place in its queue, and chains that queue took every turn (00:41-03:14 EST 12-10)
  local what=$1 i odd=0 rc
  for i in $(seq 600); do
    if ! ssh -o BatchMode=yes -o ConnectTimeout=10 $BOX true 2> /dev/null; then
      [ $((i % 10)) = 1 ] && say "$what: no ssh route to $BOX yet (a route question, the box is not marked down)"
      sleep 60; continue
    fi
    $TTP occupancy $BOX --step test > $D/chain/occupancy.out 2>&1; rc=$?
    [ $rc = 0 ] && return 0
    if [ $rc != 75 ]; then
      odd=$((odd + 1)); say "$what: the occupancy check gave rc $rc ($odd of 5)"
      [ $odd -ge 5 ] && return 90
    elif [ $((i % 10)) = 1 ]; then say "$what: a stream holds $BOX, waiting"; fi
    sleep 60
  done
  return 91
}
locked() {  # locked <name> <command...>: the command under the box's lock, its output in $D/chain/<name>.log
  local name=$1 i rc; shift
  for i in $(seq 24); do
    wait_free $name || return $?
    say "$name: in the queue of \`ttp lock $LOCK\` (served in arrival order, up to 3000 s a turn)"
    $TTP lock --timeout 3000 $LOCK -- "$@" >> $D/chain/$name.log 2>&1; rc=$?
    [ $rc = 75 ] || return $rc
    # asked off after its device opened: a started job (counted, never sent again under this tag), not a wait
    grep -aq "^job1689 .* start $name: " $D/chain/$name.log 2> /dev/null && return 7
    say "$name: no hold of $LOCK yet (rc 75: not granted in 3000 s, or asked off before the job began); queueing again"
    sleep 15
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
  rs $a --include=arm.json --include=done --include=stopped --include=setup.jsonl --include=rungs.jsonl \
    --include=prompt.jsonl --exclude='*' \
    $BOX:$T/out/t1689/$a/ $D/out/$a/ || return 1
  $SSH $BOX "nice -n 19 grep -ahE 'T1689 |job1689 |Out of Memory|DRAM' $T/jobs/1689-$a-*/run.log | cut -c1-400 | tail -n 400" \
    > $D/out/$a/log-lines.txt 2>> $D/chain/fetch.log || say "fetch $a: the log lines did not come"
  return 0
}
step_done() { grep -q "^$1 rc=0\$" $ST; }
tail_log() { [ -n "${1:-}" ] && tail -n 20 $1 2> /dev/null | cut -c1-300; }
started() { grep -cE '^(TOP|WARM)-[0-9]+ rc=' $ST; }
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
if ! step_done stage; then  # the stage touches no device: files only, in FastH3's own folder, so it runs without the box lock
  STEP=stage; bash $H/stage1689.sh $C >> $D/chain/stage.log 2>&1; rc=$?
  if [ $rc != 0 ] || ! grep -q "^STAGE1689 OK ${C:0:12}\$" $D/chain/stage.log; then
    say "stage rc=$rc; its last lines:"; tail_log $D/chain/stage.log; fail "stage rc=$rc"
  fi
  echo "stage rc=0" >> $ST; say "stage: $(tail -n 1 $D/chain/stage.log)"
fi

# --- the jobs: plan1689.py names each one from the fetched arm.json files
PREV=
while :; do
  n=$(started)
  read -r a skip clips est cneed <<< "$(python3 $H/plan1689.py $D/out $ST)"
  case "$a" in
    DONE) SAID=1; echo "CHAIN1689 DONE: after $n jobs: $skip $clips $est $cneed"; exit 0 ;;
    TOP|WARM) ;;
    *) fail "plan1689.py named no job: '$a'" ;;
  esac
  if [ "$n" -ge $MAXJOBS ]; then SAID=1; echo "CHAIN1689 DONE: $n jobs used; not run: $a"; exit 0; fi
  tag=$a-$((n + 1)); STEP="job $tag"; LASTLOG=$D/chain/$tag.log
  rc=76
  for try in 1 2 3; do
    say "job $tag starts (try $try): skip $skip, clips $clips, est $est, clip need $cneed"
    locked $tag bash $H/chain1689.sh _job $BOX $T $tag 570 $a $skip $clips $est $cneed; rc=$?
    [ $rc = 76 ] || break
    say "job $tag: Quad's soak had not handed the box over; nothing was opened"; sleep 120
  done
  case $rc in
    2|3|75|76|90|91) say "job $tag was not started (rc $rc); its last lines:"; tail_log $LASTLOG; fail "job $tag not started, rc $rc" ;;
  esac
  echo "$tag rc=$rc" >> $ST
  fetch $a || say "fetch $a: the small files did not come"
  say "job $tag rc=$rc; done: $(head -c 400 $D/out/$a/done 2> /dev/null | tr '\n' ' '); stopped: $(head -c 200 $D/out/$a/stopped 2> /dev/null | tr '\n' ' ')"
  $TTP progress report result --key job-$tag "rc=$rc $(head -c 200 $D/out/$a/done 2> /dev/null | tr '\n' ' ')" > /dev/null 2>&1 || true
  if [ "$n" = 0 ]; then  # the first job (arm TOP) has ended: the FIRST line, from its done file (else from its stopped file)
    first=$(head -c 300 $D/out/$a/done 2> /dev/null | tr '\n' ' ')
    [ -n "$first" ] || first="no done file; stopped: $(head -c 240 $D/out/$a/stopped 2> /dev/null | tr '\n' ' ')"
    $TTP progress report result --key first "FIRST: job $tag rc=$rc $first" > /dev/null 2>&1 || true
  fi
  case $rc in
    0|7|255) PREV=$rc ;;
    6) say "job $tag failed (rc 6); its last lines:"; tail_log $LASTLOG
       [ "$PREV" != 6 ] || fail "two failed jobs in a row, the last is $tag"
       PREV=6 ;;
    *) say "job $tag rc=$rc; its last lines:"; tail_log $LASTLOG; fail "job $tag rc=$rc" ;;
  esac
done
