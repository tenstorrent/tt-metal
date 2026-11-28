#!/bin/bash
# wait871.sh: t871's retry_when probe (read-only, model-free). Mode file wait871.mode:
# "both" (default) = exit 0 once the blx04 chain chain871 ended (its end marker, its detach rc file, or its process
#   gone) and the exabox run named in wait871.run is over too, or 45 min after the chain ended whatever exabox
#   says, or at the deadline; "blx04" = the chain alone; "exabox" = the exabox run alone (255 while the connection
#   is down). The exabox status is asked only once the chain ended, one call a probe. Exit 1 while waiting.
R=/home/smarton/fasth3/tt-metal; T=$R/tt-project/t871; D=$R/tt-project/state/runs/3289
mode=$(cat $T/wait871.mode 2>/dev/null || echo both)
DL=$(cat $T/wait871.deadline 2>/dev/null || echo 1795851900)
now=$(date +%s)
[ $now -lt $DL ] || { echo "t871: deadline passed (mode $mode): judge what is there"; exit 0; }
sum=$(python3 $T/sum871.py 2>/dev/null | cut -c1-200)
if [ "$mode" != exabox ]; then
  ended=; pid=$(cat $T/chain871.pid 2>/dev/null)
  if [ -e $T/chain871.done ]; then ended="blx04 chain ended ($(cat $T/chain871.done))"; ref=$T/chain871.done
  elif [ -e $D/chain871.rc ]; then ended="blx04 chain's process ended without its marker (rc $(cat $D/chain871.rc))"; ref=$D/chain871.rc
  elif [ -n "$pid" ] && ! grep -aq chain871 /proc/$pid/cmdline 2>/dev/null; then
    echo "t871: blx04 chain's process $pid is gone without a marker: relaunch it"; exit 0; fi
  [ -n "$ended" ] || { echo "t871: waiting on the blx04 broker (chain871: $(tail -1 $T/chain871.state 2>/dev/null | tr '\t' ' ')): $sum"; exit 1; }
  [ "$mode" = both ] || { echo "t871: $ended: $sum"; exit 0; }
  [ $((now - $(stat -c %Y $ref))) -lt 2700 ] || { echo "t871: $ended 45 min ago, exabox run not over: judge blx04's results: $sum"; exit 0; }
fi
run=$(cat $T/wait871.run 2>/dev/null)
[ -n "$run" ] || { echo "t871: mode exabox without a run name in wait871.run"; exit 0; }
out=$(timeout 50 $R/tt-project/exabox/submit.sh status $run 2>&1); rc=$?
last=$(echo "$out" | grep -E '^queue:|^chain:' | tail -2 | tr '\n' ' ' | cut -c1-220)
case $rc in
  0) echo "t871: ${ended:+$ended; }exabox run $run is over: $(echo "$out" | tail -1 | cut -c1-160)"; exit 0;;
  1) echo "t871: ${ended:+$ended; }waiting on exabox run $run: $last"; exit 1;;
  255) echo "t871: exabox connection down, run $run not asked"; exit 255;;
  *) echo "t871: status of $run gave rc $rc: $(echo "$out" | tail -1 | cut -c1-160)"; exit 1;;
esac
