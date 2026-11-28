#!/bin/bash
# wait871.sh: t871's retry_when probe (read-only, model-free): exit 0 once both exabox runs (a = op rows, b = clip)
# ended or a submit failed, 1 while one still runs or waits, 255 while the exabox connection is down.
# One status call a probe: run b is asked only once run a ended (its end is remembered in state/).
R=/home/smarton/fasth3/tt-metal; D=$R/tt-project/state/runs/3232; S=$R/tt-project/t871/state; mkdir -p $S
for n in a b; do
  [ ! -e $S/ended.$n ] || continue
  [ -e $D/sub871$n.rc ] || { echo "t871: submit $n has not returned yet (exabox lock or sync)"; exit 1; }
  name=t871-op; [ $n = a ] || name=t871-clip
  run=$(grep -oE "$name-[0-9]{4}T[0-9]{6}" $D/sub871$n.log | head -1)
  [ -n "$run" ] || { echo "t871: submit $n returned without a run name: look at $D/sub871$n.log"; exit 0; }
  $R/tt-project/exabox/submit.sh status $run > $S/status.$n 2>&1; rc=$?
  case $rc in
    0) echo $run > $S/ended.$n;;
    1) echo "t871: run $run still runs: $(tail -1 $S/status.$n | cut -c1-160)"; exit 1;;
    255) echo "t871: exabox connection down, run $run not asked"; exit 255;;
    *) echo "t871: status of $run gave rc $rc: $(tail -1 $S/status.$n | cut -c1-160)"; exit 0;;
  esac
done
echo "t871: both runs ended: $(cat $S/ended.a) $(cat $S/ended.b)"; exit 0
