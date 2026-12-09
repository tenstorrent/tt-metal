#!/usr/bin/env bash
# chain1667.sh <commit> [0|1]
# FastH3 task 1667, blx04 side: the timing row, then the same-noise pair on yyz2-d30u08, from chain1663.sh. Launched
# detached (see README-pair.md). The optional 0|1 goes to stage1667.sh (sharded DiT weights off/on for all jobs).
#   wait for the box's lock (free, nobody queues) and its occupancy check; stage under the lock; the timing job
#   (both rungs in one job, drive1667.py's T1667_ARM=timing), then arm old, then arm new, each job under the lock
#   after a fresh wait; small files home; frames and sound to the CPU host; measure.
#   A timing saving under $MINSAVE s a step ends the chain before the pair ("CHAIN1667 DONE: timing only").
# State: $D/chain/state. A relaunch resumes: a step in the state is never sent again. Last line of the output:
# "CHAIN1667 DONE" or "CHAIN1667 FAILED: <step>". Every wait is a plain sleep; nothing is signalled from here
# but, on a stop of this chain or a yield of the lock, the box job through its own `job1667.sh stop <tag>`.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; H=$P/t1667; G=$P/worktrees/t1667; TTP=$P/harness/bin/ttp
BOX=yyz2-d30u08; LOCK=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
CPUH=yyz2-c31u02; CT=/mnt/raid/smarton/fasth3-t1667
D=/home/smarton/fasth3/data/t1667; ST=$D/chain/state; DONE=$D/chain/done
MINSAVE=0.5   # s a step; the landing needs 1.5 (the spec's stop rule), a pair for a proposal needs this much
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a --partial --timeout=120 --max-size=20m --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }

# --- _job <box> <lane> <tag> <budget> <arm>: the job itself, run under the lock by the chain below
if [ "${1:-}" = _job ]; then
  shift; BOX=$1; T=$2; TAG=$3; shift 2
  up=; for _ in $(seq 8); do if $SSH $BOX true; then up=1; break; fi; sleep 15; done
  [ -n "$up" ] || { echo "chain1667 _job: no ssh route to $BOX in 8 tries; the job was not started"; exit 75; }
  ASKED=; trap 'ASKED=1' TERM HUP INT
  $SSH -o ServerAliveInterval=30 $BOX $T/bin/job1667.sh run "$@" &
  JP=$!; wait $JP; rc=$?
  if [ -n "$ASKED" ]; then
    # the lock is asked back, or the chain is stopped: the box job is told to stop; its driver closes the device.
    # The lock is kept until the box job has ended (as after a lost ssh below), so nobody starts on chips it still holds
    trap '' TERM HUP INT
    echo "chain1667 _job: asked to stop; telling the box job $TAG to stop"
    ssh -o BatchMode=yes -o ConnectTimeout=6 $BOX "$T/bin/job1667.sh stop $TAG"
    wait $JP
    for _ in $(seq 42); do $SSH $BOX "flock -n $T/job.lock true" && break; sleep 15; done
    exit 75
  fi
  if [ $rc = 255 ]; then
    for _ in $(seq 42); do sleep 15; $SSH $BOX "flock -n $T/job.lock true" && break; done
  fi
  exit $rc
fi

[ $# -ge 1 ] || { echo "usage: chain1667.sh <commit> [0|1]"; echo "CHAIN1667 FAILED: usage"; exit 2; }
FSDP=${2:-}; case $FSDP in ''|0|1) ;; *) echo "CHAIN1667 FAILED: the second argument is 0, 1 or nothing"; exit 2 ;; esac
C=$(git -C $G rev-parse --verify --quiet "$1^{commit}") || { echo "CHAIN1667 FAILED: no commit $1 in $G"; exit 2; }
mkdir -p $D/chain $D/out || { echo "CHAIN1667 FAILED: mkdir $D/chain $D/out"; exit 1; }
rm -f $DONE
STEP=start; SAID=   # an end without fail() or DONE (a signal) still prints the last line
trap 'rc=$?; [ -n "$SAID" ] || echo "CHAIN1667 FAILED: $STEP (stopped, rc $rc)"; echo $rc > $DONE' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'exit 129' HUP
touch $ST
fail() { SAID=1; echo "CHAIN1667 FAILED: $*"; exit 1; }
if grep -q '^commit ' $ST; then
  grep -q "^commit $C\$" $ST || fail "the state $ST belongs to another commit ($(grep '^commit ' $ST | head -n 1)); move $D/chain away first"
else
  echo "commit $C" >> $ST
fi
say "chain1667: commit ${C:0:12}${FSDP:+, sharded DiT weights pinned to $FSDP}; state: $(tr '\n' ';' < $ST | cut -c1-300)"

wait_free() {  # the lock is free and nobody queues, and the box may run a test step: once a minute, 10 hours at most
  local what=$1 n=0 odd=0 rc
  while :; do
    # queue order (coordinator, 17:10 EST 12-09): task 1672's jobs go first. While it runs, the lock is taken only when
    # it is free and nobody queues; else this chain queues in arrival order (QUEUE=1: the lock call waits its turn)
    QUEUE=; case $($TTP task FastH3 show 1672 2>/dev/null | grep -m 1 -o 'status: [a-z_]*') in ''|'status: running') ;; *) QUEUE=1 ;; esac
    # the ssh route to the box and to the CPU host must answer before the lock is taken: never hold the lock on a dead route
    if ! { ssh -o BatchMode=yes -o ConnectTimeout=10 $BOX true && ssh -o BatchMode=yes -o ConnectTimeout=10 $CPUH true; } > $D/chain/route.out 2>&1; then
      rc=75; [ $((n % 15)) = 0 ] && say "$what: ssh route down: $(tail -n 1 $D/chain/route.out | cut -c1-160)"
    elif [ -n "$QUEUE" ]; then rc=0; else $TTP lock --probe $LOCK > $D/chain/probe.out 2>&1; rc=$?; fi
    if [ $rc = 0 ]; then
      $TTP occupancy $BOX --step test > $D/chain/occupancy.out 2>&1; rc=$?
      [ $rc = 0 ] && return 0
      [ $rc = 75 ] || { odd=$((odd + 1)); say "$what: occupancy check rc=$rc: $(tail -n 1 $D/chain/occupancy.out | cut -c1-200)"; }
    elif [ $rc != 75 ]; then
      odd=$((odd + 1)); say "$what: lock probe rc=$rc: $(tail -n 1 $D/chain/probe.out | cut -c1-200)"
    fi
    [ $odd -ge 5 ] && return 90
    n=$((n + 1)); [ $n -ge 600 ] && { say "$what: the lock or the box was not free in 10 hours"; return 91; }
    [ $((n % 15)) = 1 ] && say "$what: the lock or the box is busy, wait $n of 600; again every 60 s"
    sleep 60
  done
}

locked() {  # locked <name> <command...>: under the box's lock after a fresh wait; 75 = wait and again
  local name=$1 rc n=0; shift
  while :; do
    wait_free $name || return $?
    echo "--- $name: $(date -u '+%F %T') UTC" >> $D/chain/$name.log
    # --timeout 20: when another job took the lock since the probe, give up (75) and wait again; 1520 when it queues
    $TTP lock --timeout ${QUEUE:+15}20 $LOCK -- "$@" >> $D/chain/$name.log 2>&1; rc=$?
    [ $rc = 75 ] || return $rc
    n=$((n + 1)); [ $n -ge 120 ] && return 75
    say "$name: busy or asked to yield (75), round $n of 120: $(grep -a . $D/chain/$name.log | tail -n 1 | cut -c1-200); again in 60 s"
    sleep 60
  done
}

rs() {
  local what=$1 i rc=1; shift
  for i in $(seq 30); do
    "${RS[@]}" "$@" >> $D/chain/fetch.log 2>&1; rc=$?; [ $rc = 0 ] && return 0
    say "fetch $what: rsync try $i of 30 rc=$rc: $(tail -n 1 $D/chain/fetch.log | cut -c1-160)"; sleep 15
  done
  return $rc
}

fetch() {  # fetch <arm>: the arm's small files and the log lines of its jobs
  local a=$1
  mkdir -p $D/out/$a || return 1
  $SSH $BOX "test -d $T/out/t1667/$a"; case $? in 1) say "fetch $a: no folder out/t1667/$a on the box"; return 1 ;; esac
  rs "arm $a" --include=arm.json --include=arm.earlier.json --include=done --include=stopped --include=setup.jsonl --include=rows.jsonl --exclude='*' \
    $BOX:$T/out/t1667/$a/ $D/out/$a/ || return 1
  $SSH $BOX "nice -n 19 grep -ahE 'T1667 |job1667 |packed sequence|denoise breakdown|reference prepare|program cache misses|ref2va [0-9]' $T/jobs/1667-$a-*/run.log | cut -c1-400 | tail -n 400" \
    > $D/out/$a/log-lines.txt 2>> $D/chain/fetch.log
  return 0
}

arm() {  # arm <timing|old|new>: jobs until the arm's done file; at most 4 jobs that started
  local a=$1 n tag rc last
  if grep -q "^$a-[0-9]* rc=0\$" $ST; then say "arm $a: done in an earlier launch"; return 0; fi
  n=$(grep -c "^$a-[0-9]* rc=" $ST)
  while [ $n -lt 4 ]; do
    n=$((n + 1)); tag=$a-$n
    locked $tag bash $H/chain1667.sh _job $BOX $T $tag 570 $a; rc=$?
    say "$tag: $(grep -a 'job1667 .*: start ' $D/chain/$tag.log 2> /dev/null | tail -n 1 | cut -c1-330)"
    say "$tag rc=$rc: $(grep -a . $D/chain/$tag.log 2> /dev/null | tail -n 1 | cut -c1-220)"
    case $rc in 75|90|91) LASTLOG=$D/chain/$tag.log; return $rc ;; esac   # it did not start: the tag is not spent
    if [ $rc = 76 ]; then   # Quad's soak had not handed the box over in 300 s of the hold: nothing opened, the tag is not spent
      SOAKN=$((${SOAKN:-0} + 1)); LASTLOG=$D/chain/$tag.log
      [ $SOAKN -lt 3 ] || return 76
      n=$((n - 1)); sleep 120; continue
    fi
    echo "$tag rc=$rc" >> $ST
    last=$(grep -a 'T1667 ' $D/chain/$tag.log 2> /dev/null | tail -n 1 | cut -c1-200)
    $TTP progress report result --key job-$tag "rc=$rc ${last:-no T1667 line}" > /dev/null 2>&1 || true
    LASTLOG=$D/chain/$tag.log
    case $rc in
      0) return 0 ;;
      7|255) ;;   # stopped on time (a weight leaf built, a stop, the deadline) or the ssh route was lost: the next tag
      *) return $rc ;;
    esac
  done
  say "arm $a: 4 jobs and no done file"; return 94
}

stream() {  # stream <arm>: frames, sound and arm.json from the box to the CPU host, through this host, sizes checked
  local a=$1 f sb sc i ok
  for i in 1 2 3 4; do $SSH $CPUH "mkdir -p $CT/pair/$a $CT/bin" && break; sleep 30; done
  for f in arm.json audio.f32 frames.raw; do
    ok=
    for i in 1 2 3; do
      sb=$($SSH $BOX "stat -c %s $T/out/t1667/$a/$f" 2>> $D/chain/stream.log)
      case $sb in ''|*[!0-9]*) say "stream $a/$f: no size from the box (try $i)"; sleep 30; continue ;; esac
      nice -n 19 $SSH $BOX "nice -n 19 cat $T/out/t1667/$a/$f" 2>> $D/chain/stream.log |
        nice -n 19 $SSH $CPUH "cat > $CT/pair/$a/$f.part && mv $CT/pair/$a/$f.part $CT/pair/$a/$f" >> $D/chain/stream.log 2>&1
      sc=$($SSH $CPUH "stat -c %s $CT/pair/$a/$f" 2>> $D/chain/stream.log)
      if [ "$sb" = "$sc" ]; then ok=1; say "stream $a/$f: $sb bytes on $CPUH"; break; fi
      say "stream $a/$f: try $i: $sb bytes on the box, ${sc:-none} on $CPUH"; sleep 30
    done
    [ -n "$ok" ] || return 1
  done
  return 0
}

step_done() { grep -q "^$1 rc=0\$" $ST; }
tail_log() { [ -n "${1:-}" ] && tail -n 20 $1 2> /dev/null | cut -c1-300; }

# --- (c) stage
STEP=stage
if ! step_done stage; then
  locked stage bash $H/stage1667.sh $C $FSDP; rc=$?
  if [ $rc != 0 ] || ! grep -q "^STAGE1667 OK ${C:0:12}\$" $D/chain/stage.log; then
    say "stage rc=$rc; its last lines:"; tail_log $D/chain/stage.log; fail "stage rc=$rc"
  fi
  echo "stage rc=0" >> $ST; say "stage: $(tail -n 1 $D/chain/stage.log)"
fi

# --- (d), (e), (f) the timing job, then the two arms, old first; each one's small files come home when its jobs end
LASTLOG=
for a in timing old new; do
  STEP="job $a"
  arm $a; rc=$?
  if ! step_done fetch-$a || [ $rc != 0 ]; then
    if fetch $a; then [ $rc = 0 ] && echo "fetch-$a rc=0" >> $ST; else say "fetch $a: the small files did not come"; [ $rc != 0 ] || fail "fetch $a"; fi
  fi
  if [ $rc != 0 ]; then
    say "arm $a rc=$rc; the last lines of its last job:"; tail_log $LASTLOG; fail "job $a rc=$rc"
  fi
  say "arm $a: $(head -c 300 $D/out/$a/done 2> /dev/null | tr '\n' ' ')"
  if [ $a = timing ]; then
    # the timing row decides whether the pair runs at all: one line, "<saving> <same request> <old> <new> <go|stop>"
    ROW=$(python3 - $D/out/timing/done $MINSAVE << 'PY'
import json, sys
d = json.load(open(sys.argv[1])); s = d.get("saving_s_a_step"); same = d.get("same_request")
ok = isinstance(s, (int, float)) and same is True and s >= float(sys.argv[2])
print(s, same, d.get("old", {}).get("steady_mean_s"), d.get("new", {}).get("steady_mean_s"), "go" if ok else "stop")
PY
    ) || fail "the timing job's done file $D/out/timing/done was not read"
    say "timing: saving, same request, old and new s a step (steady mean): $ROW"
    $TTP progress report result --key timing "saving same old new: $ROW" > /dev/null 2>&1 || true
    case $ROW in
      *" go") ;;
      *) SAID=1; echo "CHAIN1667 DONE: timing only ($ROW): the saving is under $MINSAVE s a step or the two arms did not run the same request, the pair is not run"; exit 0 ;;
    esac
  fi
done

$SSH $BOX "nice -n 19 grep -ahE 'T1667 |job1667 |packed sequence|denoise breakdown|reference prepare|program cache misses' $T/out/t1667/run.log | cut -c1-400 | tail -n 800" \
  > $D/out/run-lines.txt 2>> $D/chain/fetch.log || say "the run log's lines did not come (see $D/chain/fetch.log)"

# --- (g) frames and sound to the CPU host
for a in old new; do
  step_done stream-$a && continue
  STEP="stream $a"
  stream $a || { tail_log $D/chain/stream.log; fail "stream $a"; }
  echo "stream-$a rc=0" >> $ST
done

# --- (h) the measure script on the CPU host, when it is there; 75 = its checks slot is busy
STEP=measure
if [ -s $H/measure1667.py ] && ! step_done measure; then
  nice -n 19 $SSH $CPUH "mkdir -p $CT/bin $CT/pair/out && cat > $CT/bin/measure1667.py" < $H/measure1667.py || fail "copy of measure1667.py to $CPUH"
  # its background check runs bgstab.py from beside it, when that is there
  [ ! -s $P/t990/bgstab.py ] || nice -n 19 $SSH $CPUH "cat > $CT/bin/bgstab.py" < $P/t990/bgstab.py || say "measure: bgstab.py was not copied"
  rc=75
  for i in $(seq 16); do
    $SSH -o ServerAliveInterval=30 $CPUH "/mnt/raid/smarton/fasth3-checks/bin/fasth3-checks-wrap bash -c '\$FASTH3_CHECKS_PY $CT/bin/measure1667.py $CT/pair/old $CT/pair/new $CT/pair/out'" \
      > $D/chain/measure.log 2>&1; rc=$?
    [ $rc = 75 ] || [ $rc = 255 ] || break
    say "measure: rc=$rc (busy or no route), try $i of 16; again in 120 s"; sleep 120
  done
  say "measure rc=$rc: $(grep -a . $D/chain/measure.log | tail -n 1 | cut -c1-220)"
  case $rc in 75|255) fail "measure rc=$rc: the checks slot stayed busy (or no route) for 30 min; a relaunch runs this step alone" ;; esac
  $SSH $CPUH "test -s $CT/pair/out/measure.json" || { tail_log $D/chain/measure.log; fail "measure rc=$rc, no measure.json"; }
  rs measure $CPUH:$CT/pair/out/measure.json $D/out/ || { tail_log $D/chain/measure.log; fail "measure rc=$rc, measure.json did not come"; }
  [ $rc = 0 ] || { tail_log $D/chain/measure.log; fail "measure rc=$rc (measure.json is in $D/out)"; }
  echo "measure rc=0" >> $ST
elif [ ! -s $H/measure1667.py ]; then
  say "no $H/measure1667.py: the pair is on $CPUH:$CT/pair, not measured"
fi
$TTP progress report result --key pair "old and new done; $D/out" > /dev/null 2>&1 || true
SAID=1; echo "CHAIN1667 DONE"
