#!/bin/bash
# t1591 chain, blx04 side. Waits until the yyz2-d30u08 lane is READY and has the base transformer and the two step
# adapters, stages task 1591's tree, driver, job script and env files there (CPU and disk only), then sends the arm
# jobs, each as its own direct run under `ttp lock yyz2-d30u08` (the lock is free for others between jobs): one model
# load per job, at most 570 s, the as-served arm S beside the arms from the same noise. A job that stops on time is
# sent again (clips done and leaves written stay). It judges nothing: the records come back to $D/out/<label>/.
# Usage: ttp detach chain1591 --idle-ok "waits on yyz2-d30u08 jobs" -- tt-project/t1591/chain1591.sh
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
D=/home/smarton/fasth3/data/t1591; TREE=0611d9e63bc9
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }

if [ "${1:-}" = _job ]; then
  # inside the lock: the job itself; after a lost ssh the lock is kept until the job has ended on the box (it ends by
  # itself inside its budget), so the other side never starts on chips our job still holds
  shift
  $SSH -o ServerAliveInterval=30 $BOX $T/bin/job1591.sh flash "$@"; rc=$?
  if [ $rc = 255 ]; then
    for _ in $(seq 42); do sleep 15; $SSH $BOX "flock -n $T/job.lock true" && break; done
  fi
  exit $rc
fi
mkdir -p $D/chain $D/out $D/tasks

# 1. the lane: READY (task 1588's proof clip), the transformer and the adapters checked against blx04's lists; at most 3 h
for i in $(seq 180); do
  M=$($SSH $BOX "cd $T && ls READY DONE-transformer DONE-adapters 2> /dev/null | wc -l") || M=no-ssh
  [ "$M" = 3 ] && break
  [ $i = 180 ] && { say "CHAIN_FAIL lane: READY, DONE-transformer, DONE-adapters: $M of 3 after 3 h"; exit 3; }
  sleep 60
done
say "lane: READY with the transformer and the adapters"

# 2. the stage: the tree of the arms (models/ only against the lane's build), the driver, the job script, the env files
$P/t1588/stage1588.sh tree $TREE > $D/chain/stage-tree.log 2>&1 \
  || { say "CHAIN_FAIL tree stage: $(tail -n 1 $D/chain/stage-tree.log | cut -c1-200)"; exit 4; }
envf() { local f=$1; shift; printf '%s\n' T1588_TREE=tree-$TREE T1588_BUILD=1 "$@" > $D/tasks/$f; }
envf t1591-hf.env T1205_FIRST=hyperflow
envf t1591-hff.env T1205_FIRST=hyperflow MINIMAX_H3_AGMM_TABLE_FLOOR=1
envf t1591-lx.env T1205_FIRST=lightx2v
envf t1591-lxf.env T1205_FIRST=lightx2v MINIMAX_H3_AGMM_TABLE_FLOOR=1
{ scp -q -o BatchMode=yes -o ConnectTimeout=15 $P/t1591/drive1591.py $BOX:$T/in/drive1591.py.new \
  && scp -q -o BatchMode=yes -o ConnectTimeout=15 $P/t1591/job1591.sh $BOX:$T/bin/job1591.sh.new \
  && scp -q -o BatchMode=yes -o ConnectTimeout=15 $D/tasks/t1591-*.env $BOX:$T/tasks/ \
  && $SSH $BOX "cd $T && mv in/drive1591.py.new in/drive1591.py && chmod +x bin/job1591.sh.new && mv bin/job1591.sh.new bin/job1591.sh && cat tree-$TREE/COMMIT | cut -c1-12"; } \
  > $D/chain/stage.log 2>&1 || { say "CHAIN_FAIL stage: $(tail -n 1 $D/chain/stage.log | cut -c1-200)"; exit 4; }
say "stage: tree $(tail -n 1 $D/chain/stage.log)"

job() {  # job <tag> <label> <plan> [env file under tasks/]: 0 done, 7 stopped on time, 255 ssh lost, else failed
  local tag=$1 rc n=0; shift
  while :; do
    $P/harness/bin/ttp occupancy $BOX --step test > $D/chain/$tag.occ 2>&1; rc=$?
    [ $rc = 0 ] || [ $rc = 75 ] || { say "$tag: occupancy check rc=$rc: $(tail -n 1 $D/chain/$tag.occ | cut -c1-200)"; return 90; }
    if [ $rc = 0 ]; then
      $P/harness/bin/ttp lock $BOX -- $P/t1591/chain1591.sh _job $tag 570 "$@" > $D/chain/$tag.log 2>&1; rc=$?
    fi
    [ $rc = 75 ] || break
    n=$((n + 1)); [ $n -ge 24 ] && break
    say "$tag: the box or its lock is busy (75), try $n; again in 5 min"; sleep 300
  done
  say "$tag rc=$rc: $(grep -a . $D/chain/$tag.log | tail -n 1 | cut -c1-220)"
  $P/harness/bin/ttp progress report result --key "t1591-$tag" "yyz2-d30u08 job $tag rc=$rc: $(grep -a . $D/chain/$tag.log | tail -n 1 | cut -c1-160)" > /dev/null 2>&1 || true
  return $rc
}

FAILS=0
run() {  # run <most jobs> <label> <plan> [env file]: sends the job again while it stops on time; then fetches the records
  local most=$1 i=0 rc; shift
  if $SSH $BOX "test -e $T/out/$1/done"; then say "$1: done already"; rc=0; else
    while :; do
      i=$((i + 1)); job $1-$i-$(date +%H%M%S) "$@"; rc=$?
      [ $rc = 0 ] && break
      { [ $rc = 7 ] || [ $rc = 255 ]; } && [ $i -lt $most ] && continue
      say "CHAIN_FAIL $1: job $i of at most $most ended rc=$rc"; FAILS=$((FAILS + 1)); break
    done
  fi
  mkdir -p $D/out/$1
  "${RS[@]}" --include='*.json' --include='*.jsonl' --include='*.mp4' --exclude='*' $BOX:$T/out/$1/ $D/out/$1/ \
    || say "$1: the records did not come back"
  return $rc
}
pl() {  # pl <clip without seed, e.g. hmos-n243-f8-t> <seed> <arm>...: per arm its warm-up clip, then its clip
  local pre=$1 s=$2 out= a; shift 2
  for a in "$@"; do out="$out,w$pre-s$s-arm$a,$pre-s$s-arm$a"; done; echo "${out#,}"
}

pl3() {  # pl3 <clip without seed> <arm>...: per arm one warm-up clip, then the clip on seeds 44, 42 and 43
  local pre=$1 out= a s; shift
  for a in "$@"; do out="$out,w$pre-s44-arm$a"; for s in 44 42 43; do out="$out,$pre-s$s-arm$a"; done; done; echo "${out#,}"
}

# 3a. the first cell (coordinator update 01:22 EST 12-09): low-res first forwards alone (L) beside as served (S) on
# seeds 44, 42 and 43, text for the seconds and the ex4 first picture for the flicker, luma and background rows
run 12 t1591-hfT3 "$(pl3 hmos-n243-f8-t S L)" t1591-hf.env && run 4 t1591-hfP3 "$(pl3 hex4s-n243-f8-a S L)" t1591-hf.env

# 3. HyperFlow 8-step, seed 44: text, first picture, first + last; then first + last on a load with the floor on.
# The first job of an adapter also writes its leaves on the box (T1588_BUILD=1), over as many jobs as it takes.
if run 12 t1591-hfT "$(pl hmos-n243-f8-t 44 S L M C N)" t1591-hf.env; then
  run 4 t1591-hfP "$(pl hex4s-n243-f8-a 44 S L M C N)" t1591-hf.env
  run 4 t1591-hfE "$(pl hex4s-n243-f8-e 44 S L M C N)" t1591-hf.env
  run 6 t1591-hfEF "$(pl hex4s-n243-f8-e 44 S M C)" t1591-hff.env
fi
# 4. H3 LightX2V, seed 44: first + last, then the same on a load with the floor on
if run 12 t1591-lxE "$(pl lex4s-n243-f4-e 44 S M Q)" t1591-lx.env; then
  run 6 t1591-lxEF "$(pl lex4s-n243-f4-e 44 S M Q)" t1591-lxf.env
fi
say "CHAIN_DONE fails=$FAILS"
[ $FAILS = 0 ]
