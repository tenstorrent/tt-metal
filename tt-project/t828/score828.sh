#!/bin/bash
# t828: score the sheet's clips with VBench, one list at a time through harness/bin/fasth3-score (the only way
# scoring starts on blx04: 4 places for all tasks, user msg 1108). Each round takes the most wanted lines still to
# score (vblist828.py), scores them, and rewrites the page. While the exabox route is switched off
# (state/fasth3-score/exabox-off) a round is 2 lines, so new clips and the route are picked up soon; once it is on,
# a round is every line left and fasth3-score sends it to exabox by itself. Ends when the device chain is done and
# nothing is left to score. A rerun resumes: scored lines are skipped.
P=/home/smarton/fasth3/tt-metal/tt-project
D=$P/t828
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
mkdir -p /home/smarton/fasth3/data/t828/vb
round=0
while :; do
  n=2
  [ -e $P/state/fasth3-score/exabox-off ] || n=64
  $PY -I $D/vblist828.py $n > $D/vb.list.tmp || exit 1
  mv -f $D/vb.list.tmp $D/vb.list
  if [ ! -s $D/vb.list ]; then
    if [ -e $D/chain828.done ]; then
      bash $D/refresh828.sh >> $D/refresh.log 2>&1
      [ -n "$($PY -I $D/vblist828.py 1)" ] && continue # the last job's clips came in meanwhile
      echo "[score828] nothing left to score $(TZ=America/Los_Angeles date '+%H:%M PST')"
      exit 0
    fi
    sleep 60
    continue
  fi
  round=$((round + 1))
  echo "[score828] round $round: $(wc -l < $D/vb.list) line(s) $(TZ=America/Los_Angeles date '+%H:%M PST')"
  cut -d' ' -f2,3 $D/vb.list
  $P/harness/bin/fasth3-score --list $D/vb.list
  rc=$?
  ok=0
  while read -r f tag dims log; do
    if grep -qs '^VB ' "$log"; then ok=$((ok + 1)); else echo "$log" >> $D/vb.failcount; fi
  done < $D/vb.list
  bash $D/refresh828.sh >> $D/refresh.log 2>&1
  echo "[score828] round $round rc=$rc scored=$ok $(TZ=America/Los_Angeles date '+%H:%M PST')"
  if [ $ok -gt 0 ]; then
    $P/harness/bin/ttp progress report result --key t828-vb-$round "VBench round $round: $ok clip set(s) scored, page rewritten" > /dev/null 2>&1
  fi
done
