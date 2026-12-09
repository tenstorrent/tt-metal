#!/bin/bash
# t1637 chain, blx04 side (after t1612/chain1612.sh). On ONE lane, each job as its own direct run under the lane's
# `ttp lock` (the lock is free for the other tasks between jobs), each 570 s at most:
#   J1 label u1637:  the unprofiled seconds of both 10 s Flash requests (text at 73,728 rows, first+last at 77,824)
#   J2 label pt1637: the text clip under the streaming profiler (job1637.sh profile mode; a prime job first if a cold
#                    clip and the CSV write cannot both fit, see job1637.sh)
#   J3 label pe1637: the first+last clip under the streaming profiler
# A job that stops on time (exit 7) or loses its ssh (255) is sent again with a new tag and the same label, 3 tries a
# job. Busy (75: the occupancy check, the lock or the job's own look at the chips): a minute later again, no try used.
# After each job its records come back to /home/smarton/fasth3/data/t1637/<label>/. At the end split1637.py makes
# rows/split-text.txt and rows/split-fl.txt, and chain1637.done gets the exit code (also on a failure).
# The steps done are in chain1637.state: a relaunch takes them as done and stays on the same lane.
# Usage: ttp detach chain1637 --idle-ok "waits on lane jobs" -- /home/smarton/fasth3/tt-metal/tt-project/t1637/chain1637.sh
#   the lane: the one with the shorter wait at its lock (`ttp lock --probe --json`), or LANE=<alias> in the environment
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; TTP=$P/harness/bin/ttp
D=/home/smarton/fasth3/data/t1637; ST=$P/t1637/chain1637.state; DONE=$P/t1637/chain1637.done
LANES=$P/harness/bin/fasth3-lanes.txt
OURS="yyz2-d30u08 yyz2-c21u08"  # the lanes job1637.sh knows; their lock name and folder are read from $LANES
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
# the plans, each on one line (stage1637.sh check reads these three lines). A token: [w = warm-up, no row]
# <scene>s-n<frames>-f<forwards>-<t text | e first and last picture>-s<seed>. Flash only.
PLAN_U=wmos-n243-f6-t-s44,mos-n243-f6-t-s44,mos-n243-f6-t-s42,wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,ex4s-n243-f6-e-s42
PLAN_T=mos-n243-f6-t-s44
PLAN_E=ex4s-n243-f6-e-s44
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }

if [ "${1:-}" = _job ]; then
  # inside the lock: _job <lane> <lane folder> <tag> <budget> <label> <plan> [<env file>]. The job itself; after a
  # lost ssh the lock is kept until the job has ended on the box (it ends by itself inside its budget), so nobody
  # starts on chips our job still holds
  shift; BOX=$1; T=$2; shift 2
  $SSH -o ServerAliveInterval=30 $BOX $T/bin/job1637.sh flash "$@"; rc=$?
  if [ $rc = 255 ]; then
    for _ in $(seq 42); do sleep 15; $SSH $BOX "flock -n $T/job.lock true" && break; done
  fi
  exit $rc
fi

mkdir -p $D/chain $D/rows
rm -f $DONE
trap 'rc=$?; echo $rc > $DONE' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'exit 129' HUP
touch $ST

# 0. the lane: the state's, else LANE, else the shorter wait at the lock (a tie: the first of $OURS)
wait_of() {  # <lock>: waiters, +1 when it is held, +50 when it is paused; 99 when the probe cannot be read
  $TTP lock --probe --json $1 2> /dev/null | python3 -c '
import json, re, sys
try:
    d = json.load(sys.stdin)
    w = d.get("waiting")
    if w is None:
        m = re.search(r"(\d+) waiting", str(d.get("line") or ""))
        w = int(m.group(1)) if m else 0
    print(int(w) + (0 if d.get("free") else 1) + (50 if d.get("paused") else 0))
except Exception:
    print(99)'
}
BOX=$(sed -n 's/^LANE=//p' $ST | tail -n 1)
if [ -n "$BOX" ]; then
  if [ -n "${LANE:-}" ] && [ "$LANE" != "$BOX" ]; then
    say "CHAIN_FAIL lane: the state has $BOX and LANE asks $LANE; all jobs of a chain run on one lane (move $ST away to start over)"; exit 2
  fi
  say "lane: $BOX (from $ST)"
elif [ -n "${LANE:-}" ]; then
  BOX=$LANE; say "lane: $BOX (LANE)"
else
  best=999
  for b in $OURS; do
    s=$(wait_of "$(grep "^$b " $LANES | cut -d' ' -f2)"); s=${s:-99}
    say "lane $b: wait score $s (waiters, +1 held, +50 paused)"
    if [ "$s" -lt $best ]; then best=$s; BOX=$b; fi
  done
  say "lane: $BOX (the shorter wait)"
fi
LOCK=$(grep "^$BOX " $LANES | cut -d' ' -f2); T=$(grep "^$BOX " $LANES | cut -d' ' -f3)
case " $OURS " in *" $BOX "*) ;; *) say "CHAIN_FAIL lane: '$BOX' is not one of $OURS"; exit 2 ;; esac
case $T in /mnt/raid/smarton/fasth3-*) ;; *) say "CHAIN_FAIL lane: '$BOX' has no line in $LANES"; exit 2 ;; esac
grep -q '^LANE=' $ST || echo "LANE=$BOX" >> $ST

# 1. the stage (it can be run again: files that are there and the same are left as they are)
$P/t1637/stage1637.sh $BOX > $D/chain/stage.log 2>&1; rc=$?
if [ $rc != 0 ] || ! grep -q "^STAGE_OK $BOX\$" $D/chain/stage.log; then
  say "CHAIN_FAIL stage: rc=$rc: $(grep -a . $D/chain/stage.log | tail -n 2 | tr '\n' ' ' | cut -c1-300)"; exit 1
fi
say "stage: $(grep -a VERIFY_OK $D/chain/stage.log | tail -n 1 | cut -c1-260)"

job() {  # job <tag> <label> <plan> [env file under tasks/]: 0 done, 7 stopped on time, 255 ssh lost, else failed
  local tag=$1 rc n=0; shift
  echo $tag >> $D/chain/$1.tags
  while :; do
    $TTP occupancy $BOX --step test > $D/chain/$tag.occ 2>&1; rc=$?
    [ $rc = 0 ] || [ $rc = 75 ] || { say "$tag: occupancy check rc=$rc: $(tail -n 1 $D/chain/$tag.occ | cut -c1-200)"; return 90; }
    if [ $rc = 0 ]; then
      $TTP lock $LOCK -- $P/t1637/chain1637.sh _job $BOX $T $tag 570 "$@" > $D/chain/$tag.log 2>&1; rc=$?
    fi
    [ $rc = 75 ] || break
    n=$((n + 1)); [ $n -ge 90 ] && break
    say "$tag: the lane or its lock is busy (75), wait $n of 90; again in 60 s"; sleep 60
  done
  # the job's own start line has the lane's uptime and load
  say "$tag: $(grep -a 'job1637 .*: start ' $D/chain/$tag.log | tail -n 1 | cut -c1-330)"
  say "$tag rc=$rc: $(grep -a . $D/chain/$tag.log | tail -n 1 | cut -c1-220)"
  return $rc
}

fetch() {  # fetch <label>: its records, the profile's two files and the job logs, back to $D/<label>; no clip, no frames
  local L=$1 tag
  mkdir -p $D/$L
  "${RS[@]}" --include='*.json' --include='progress.jsonl' --include='results.jsonl' --include='setup.jsonl' --include='ops.*.csv' --exclude='*' \
    $BOX:$T/out/$L/ $D/$L/ > $D/chain/fetch-$L.log 2>&1 || say "fetch $L: rsync rc=$?: $(tail -n 1 $D/chain/fetch-$L.log | cut -c1-200)"
  for tag in $(sort -u $D/chain/$L.tags 2> /dev/null); do
    [ -s $D/$L/$tag.flash.log ] || "${RS[@]}" $BOX:$T/jobs/$tag/flash.log $D/$L/$tag.flash.log >> $D/chain/fetch-$L.log 2>&1 || true
  done
  say "fetch $L: $(ls $D/$L | grep -c '\.json$') json, $(ls $D/$L | grep -c '\.csv$') csv, $(ls $D/$L | grep -c '\.flash\.log$') job logs in $D/$L"
}

run() {  # run <step> <tag prefix> <label> <plan> [env file]: at most 3 jobs; again only after 7 (on time) or 255 (ssh)
  local step=$1 pre=$2 i=0 rc=1 tag; shift 2
  if grep -q "^$step=done " $ST; then say "$step: done already ($(grep "^$step=done " $ST | tail -n 1))"; return 0; fi
  while [ $i -lt 3 ]; do
    i=$((i + 1)); tag=$pre$i-$(date +%H%M%S)
    job $tag "$@"; rc=$?
    fetch $1
    if [ $rc = 0 ]; then echo "$step=done $tag" >> $ST; say "$step: done with job $i ($tag)"; return 0; fi
    [ $rc = 7 ] || [ $rc = 255 ] || break
  done
  say "FAILED $step: job $i of at most 3 ended rc=$rc"; return $rc
}

split() {  # split <step> <label> <clip token without its seed> <out name>: the table of one rung
  local tag js=() s
  tag=$(sed -n "s/^$1=done //p" $ST | tail -n 1)
  if [ -z "$tag" ] || [ ! -s $D/$2/prof.$tag.json ] || [ ! -s $D/$2/ops.$tag.csv ]; then say "split $4: no profile of step $1 in $D/$2"; return 1; fi
  for s in 44 42; do [ ! -s $D/u1637/u1637-$3-s$s.json ] || js+=($D/u1637/u1637-$3-s$s.json); done
  [ ${#js[@]} -gt 0 ] || say "split $4: no unprofiled record of $3 in $D/u1637: the table has no overhead row"
  (cd $D/rows && $P/harness/bin/fasth3-cpu $PY -I $P/t1637/split1637.py $D/$2/prof.$tag.json $D/$2/ops.$tag.csv \
    ${js[@]+--unprofiled-json "${js[@]}"} --out $D/rows/$4 > $D/chain/$4.out 2> $D/chain/$4.err) \
    || { say "split $4 failed: $(grep -a . $D/chain/$4.err | tail -n 1 | cut -c1-220)"; return 1; }
  say "split $4: $D/rows/$4.txt, $(grep -a 'wall of one profiled forward' $D/rows/$4.txt | tr -s ' ' | cut -c1-120)"
}

# 2. the three jobs. A lane that cannot take a job at all (3 a file is missing, 4 not 32 chips, 75 busy for 90 min,
# 90 the occupancy check itself failed) ends the chain there: the next job would meet the same
F=0
for step in "J1 1637u u1637 $PLAN_U" "J2 1637t pt1637 $PLAN_T t1637-prof.env" "J3 1637e pe1637 $PLAN_E t1637-prof.env"; do
  run $step; rc=$?
  [ $rc = 0 ] && continue
  F=1
  case $rc in 3|4|75|90) say "CHAIN_FAIL lane $BOX cannot take the job (rc=$rc); the later jobs are not sent"; exit 1 ;; esac
done

# 3. the two tables (CPU only, through fasth3-cpu)
split J2 pt1637 mos-n243-f6-t split-text || F=1
split J3 pe1637 ex4s-n243-f6-e split-fl || F=1
if [ $F = 0 ]; then say "CHAIN_DONE: $D/rows/split-text.txt $D/rows/split-fl.txt"; exit 0; fi
say "CHAIN_FAIL: see the FAILED and split lines above"
exit 1
