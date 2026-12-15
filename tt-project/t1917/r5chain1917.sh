#!/bin/bash
# task 1917, on yyz2-d35u02's host CPUs (CPU only; no device, no sudo): R5 fp32, R5 bf16, then fl243 fp32, each forward 1 only.
# r5chain1917.sh <T> <LANE> <VENV> <CPUS> <THREADS>   started with setsid nohup by r5start1917.sh; ends by itself
# r5chain1917.sh --stop <T>                           ends the chain and its run at once (only pids this chain recorded)
set -u
if [ "${1:-}" = --stop ]; then
  T=$2; D=$T/detach; touch $T/stop
  p=$(cat $D/r5chain.pid 2>/dev/null)
  [ -n "$p" ] && grep -qa r5chain1917 /proc/$p/cmdline 2>/dev/null && kill -TERM $p && echo "chain $p: TERM"
  sleep 5
  for o in ref-eros-fl-s42-fp32 ref-eros-fl-s42-bf16 ref-fl243-s42-fp32; do
    q=$(cat $T/$o/pid 2>/dev/null)
    [ -n "$q" ] && grep -qa ref1917 /proc/$q/cmdline 2>/dev/null && kill -TERM $q && echo "$o python $q: TERM"
  done
  sleep 10
  [ -n "$p" ] && [ -d /proc/$p ] && grep -qa r5chain1917 /proc/$p/cmdline 2>/dev/null && echo "chain $p still alive" || echo "chain gone"
  exit 0
fi
T=$1; LANE=$2; VENV=$3; CPUS=$4; THREADS=$5; D=$T/detach
mkdir -p $D; echo $$ > $D/r5chain.pid
CH=""; rc=0
trap '[ -n "$CH" ] && kill -TERM $CH 2>/dev/null; echo 143 > $D/r5chain.rc; exit 143' TERM INT
step() {  # step NAME env... : one blocking launcher run, its exit code in $D/r5-NAME.rc
  local n=$1; shift
  [ -e $T/stop ] && { rc=75; echo $rc > $D/r5-$n.rc; return $rc; }
  date +%s > $D/r5-$n.start
  env T=$T LANE=$LANE VENV=$VENV CPUS=$CPUS THREADS=$THREADS SEED=42 FRAMES=243 "$@" > $D/r5-$n.log 2>&1 &
  CH=$!; wait $CH; rc=$?; CH=""; echo $rc > $D/r5-$n.rc; date +%s > $D/r5-$n.end; return $rc
}
E=$T/bin/cpu1917e.sh
step fp32 OUT=ref-eros-fl-s42-fp32 DTYPE=float32 REQ=eros bash $E || { echo $rc > $D/r5chain.rc; exit $rc; }
step bf16 OUT=ref-eros-fl-s42-bf16 DTYPE=bfloat16 REQ=eros TEXT_STATE=$T/ref-eros-fl-s42-fp32/text-state.pt bash $E \
  || { echo $rc > $D/r5chain.rc; exit $rc; }
# fl243: plain first + last at 243 frames, forward 1 (the launcher ends with 10 after a stop-after: no DONE)
TS=$T/in/fl/text-state.pt
step fl243 OUT=ref-fl243-s42-fp32 DTYPE=float32 REQ=fl STOP_AFTER=1 PROMPT=$T/in/ex4-prompt.txt FIRST=$T/in/eros/first.png \
  LAST=$T/in/eros/last.png $([ -s $TS ] && echo TEXT_STATE=$TS) bash $T/bin/cpu1917.sh
[ $rc = 10 ] && [ -s $T/ref-fl243-s42-fp32/forward00.pt ] && rc=0
echo $rc > $D/r5chain.rc; exit $rc
