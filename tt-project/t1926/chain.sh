#!/bin/bash
# t1926: the compile-only warm passes and the proof on yyz2-d30u08, each a broker job that ends by itself.
# Launch: ttp detach t1926-chain --idle-ok "waits on the yyz2-d30u08 broker" --step none -- bash tt-project/t1926/chain.sh
# The warm passes 1-3 ran on tree 6e3ab229be9b (same build and kernels); the proof runs on the landing head.
# A relaunch goes on where the last one stopped: a judged pass is not sent again, a job still in the queue is adopted.
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
H=/home/smarton/fasth3/tt-metal/tt-project/harness; K=$H/templates/broker-box
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1926; SHA=c17e9ede81bb; TREE=$Q/tree-$SHA
WANT=cb3e5994dbb07653; WANTSOUND=6de36759eb4e705f
export BROKER_BOX_STATE=$D/broker; mkdir -p $D/broker $D/rows
SSH=(timeout 60 ssh -n -o BatchMode=yes -o ConnectTimeout=15 $BOX)
say() { echo "$(TZ=America/Los_Angeles date +%H:%M:%S) $*" | tee -a $D/proof.log; }

cell() { # cell <name> <arms> <most passes> <quiet 0|1> [NAME=value for the job ...]
  local name=$1 left=$2 max=$3 quiet=$4 pass=0 n r rc ptag; shift 4
  [ -e $D/rows/$name.ok ] && { say "cell $name: proven by an earlier launch"; return 0; }
  while [ $pass -lt $max ]; do
    pass=$((pass + 1)); ptag=$name-p$pass
    if ! grep -q "^VERDICT" $D/rows/$ptag.judge 2> /dev/null; then
      n=0 # task 1908's jobs go first: one read of the queue before a send
      while :; do
        "${SSH[@]}" "tt-device-mcp status 1 2>/dev/null | sed -n '/^RUNNING/,/^RECENT/p' | grep -q '/t1908/'"; r=$?
        [ $r = 1 ] && break
        n=$((n + 1)); [ $n -ge 40 ] && { say "cell $name pass $pass: the queue read said $r for an hour; the chain stops"; return 75; }
        sleep 90
      done
      n=0
      while :; do
        BROKER_BOX_QUIET=$quiet $K/send.sh run $BOX 1926 $ptag 570 "t1926 $name pass $pass ($left)" -- \
          env "$@" bash $Q/bin/job1926.sh $TREE $SHA $T/build-91b739f8f40b $left voice serving lx 0 0 < /dev/null >> $D/send.log 2>&1; rc=$?
        [ $rc = 75 ] || break # 75: the broker took no job or the job opened nothing; its .job file stays, so a waiting job is adopted
        n=$((n + 1)); [ $n -ge 40 ] && { say "cell $name pass $pass: send.sh said 75 forty times; the chain stops"; return 75; }
        sleep 90
      done
      for n in 1 2 3; do
        "${SSH[@]}" "cat $Q/out/$ptag/rows.jsonl; grep -a -E '^job1926|=== arm|adaLN tables|^JIT cache stats|t_factor=|PERF audio_encode|[0-9]+ (passed|failed)' $Q/out/$ptag/job.log; grep -a -h 'tag=t1926-$ptag ' $T/quiet/rows.log 2> /dev/null | tail -n 1; [ $rc = 0 ] || { echo '--- the log, last 60 lines'; tail -n 60 $Q/out/$ptag/job.log | cut -c1-300; }" > $D/rows/$ptag.txt 2>> $D/send.log
        grep -q "^job1926 ends" $D/rows/$ptag.txt && break
        sleep 60
      done
      [ $rc = 0 ] || { say "cell $name pass $pass ($left): send.sh run ended with $rc; rows in rows/$ptag.txt; the chain stops"; return 1; }
      python3 $D/judge.py $D/rows/$ptag.txt $name $pass $WANT $WANTSOUND $left > $D/rows/$ptag.judge.new 2>&1
      mv $D/rows/$ptag.judge.new $D/rows/$ptag.judge
      say "cell $name pass $pass ($left):"; tee -a $D/proof.log < $D/rows/$ptag.judge
    fi
    grep -q "^VERDICT ok" $D/rows/$ptag.judge || { say "cell $name pass $pass: no VERDICT ok; the chain stops"; return 1; }
    left=$(sed -n "s/^LEFT //p" $D/rows/$ptag.judge)
    [ "$left" = - ] && { touch $D/rows/$name.ok; say "cell $name: proven after $pass passes"; return 0; }
  done
  say "cell $name: arms $left not proven in $max passes; the chain stops"; return 1
}

say "chain starts (tree $SHA)"
# warm: the lazy arms and the device test first, so the new default is read in the first pass; a cold arm may start
# whenever its NEED + MARGIN s are left and stops itself MARGIN s before the job's limit.
# The `first` order compiles about 440 kernel sources again in every pass (passes 2-4: 459, 442, ...; no new hash folder
# is born in the cache, so the same kernels are built again) and takes 400-410 s: it never reaches 0 and no second arm
# fits beside it. So a first-order arm is a job of its own, proven by its clip, its split and its own end; `first` of
# pass 4 and `firstd` of pass 5 run on the landing head.
export T1926_ANYCOMP=first,firstd
cell warm lazy,lazyd,enctest,first,firstd 8 0 T1926_NEED=120 T1926_MARGIN=80 || exit $?
# the lazy pair on the landing head, with the box quiet for the timed encodes: split off against on in one job
cell pl lazy,lazyd 3 1 T1926_MARGIN=70 T1926_NEED=100 || exit $?
say "chain done: warm (first and firstd on the landing head) and pl proven"
