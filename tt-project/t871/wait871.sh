#!/bin/bash
# wait871.sh: t871's retry_when probe (read-only, model-free, local files only unless the mode is exabox).
# Mode file wait871.mode: "blx04" (default) = exit 0 once the blx04 chain chain871 ended (its end marker, its
# detach rc file, or its process gone) or at the deadline; "exabox" = exit 0 once the exabox run named in
# wait871.run ended (one status call a probe; 255 while the connection is down) or at the deadline.
# Exit 1 while waiting.
R=/home/smarton/fasth3/tt-metal; T=$R/tt-project/t871; D=$R/tt-project/state/runs/3289
mode=$(cat $T/wait871.mode 2>/dev/null || echo blx04)
DL=$(cat $T/wait871.deadline 2>/dev/null || echo 1795851900)
now=$(date +%s)
[ $now -lt $DL ] || { echo "t871: deadline passed (mode $mode): judge what is there"; exit 0; }
sum=$(python3 $T/sum871.py 2>/dev/null | cut -c1-200)
if [ "$mode" = blx04 ]; then
  [ ! -e $T/chain871.done ] || { echo "t871: blx04 chain ended ($(cat $T/chain871.done)): $sum"; exit 0; }
  [ ! -e $D/chain871.rc ] || { echo "t871: blx04 chain's process ended without its marker (rc $(cat $D/chain871.rc))"; exit 0; }
  pid=$(cat $T/chain871.pid 2>/dev/null)
  if [ -n "$pid" ] && ! grep -aq chain871 /proc/$pid/cmdline 2>/dev/null; then
    echo "t871: blx04 chain's process $pid is gone without a marker: relaunch it"; exit 0; fi
  echo "t871: waiting on the blx04 broker (chain871: $(tail -1 $T/chain871.state 2>/dev/null | tr '\t' ' ')): $sum"; exit 1
fi
run=$(cat $T/wait871.run 2>/dev/null)
[ -n "$run" ] || { echo "t871: mode exabox without a run name in wait871.run"; exit 0; }
out=$($R/tt-project/exabox/submit.sh status $run 2>&1); rc=$?
last=$(echo "$out" | grep -E '^queue:|^chain:' | tail -2 | tr '\n' ' ' | cut -c1-220)
case $rc in
  0) echo "t871: exabox run $run is over: $(echo "$out" | tail -1 | cut -c1-160)"; exit 0;;
  1) echo "t871: waiting on exabox run $run: $last"; exit 1;;
  255) echo "t871: exabox connection down, run $run not asked"; exit 255;;
  *) echo "t871: status of $run gave rc $rc: $(echo "$out" | tail -1 | cut -c1-160)"; exit 1;;
esac
