#!/bin/bash
# task 1436 wake probe (read-only, run from the project root; it writes nothing): exit 0 when a clip's rows' inputs are ready or
# given up, a box reported FAILED or YIELD, the RATE note or the progress record could not be sent, the post watcher is gone, or a
# render is late; exit 1 with one constant line while none of these holds. It reads only the watcher's files on blx04 (no ssh).
# Handled events are marked by the task's runs under /home/smarton/fasth3/data/t1436/probe/ (<NAME>.rows, <BOX>.bad).
R=/home/smarton/fasth3/tt-metal; T=$R/tt-project/t1436; D=/home/smarton/fasth3/data/t1436; W=$D/watch; P=$D/probe
RC=${PROBE1436_RC:-$R/tt-project/state/runs/5200/post1436w.rc}
now=$(date +%s); left=0
while read -r box key seed name twin; do
  [ -n "${box:-}" ] || continue
  O=$D/post/$name
  if [ -e "$O/DONE" ] || [ -e "$O/GIVEUP" ]; then
    [ -e "$P/$name.rows" ] || { echo "t1436: $name: rows' inputs $( [ -e "$O/DONE" ] && echo ready || echo 'given up') in $O"; exit 0; }
    continue
  fi
  left=$((left + 1))
  bad=$(sed '/^==ROWS/,$d' "$W/$box.txt" 2> /dev/null | grep -c -E ' (FAILED|YIELD) ')
  [ "$bad" -gt "$(cat "$P/$box.bad" 2> /dev/null || echo 0)" ] && { echo "t1436: $box reports $bad FAILED or YIELD rows ($W/$box.txt)"; exit 0; }
  [ -e "$W/$name.rate.fail" ] && { echo "t1436: the RATE note of $name was not sent ($W/$name.rate.fail)"; exit 0; }
  if [ -s "$W/$name.eta" ]; then
    [ "$now" -gt $(( $(cat "$W/$name.eta") + 2700 )) ] && [ ! -e "$P/$name.late" ] && { echo "t1436: $name is 45 minutes past its estimated end"; exit 0; }
  elif [ "$now" -gt "$(date -u -d '2026-12-07 16:45' +%s)" ] && [ ! -e "$P/$name.late" ]; then
    echo "t1436: $name has no RATE row by 08:45 PST"; exit 0
  fi
done < "$T/bf-post.txt"
if [ $left -gt 0 ]; then
  [ -e "$RC" ] && { echo "t1436: the post watcher ended with clips left (rc $(cat "$RC"))"; exit 0; }
  [ $(( now - $(cat "$W/progress.last" 2> /dev/null || echo "$now") )) -gt 6900 ] && { echo "t1436: no progress record taken in 115 minutes"; exit 0; }
  [ -e "$W/count" ] && [ $(( now - $(stat -c %Y "$W/count") )) -gt 9000 ] && [ ! -e "$P/stale" ] && { echo "t1436: the watcher saw no new piece in 150 minutes"; exit 0; }
fi
echo "t1436: renders run; no clip ended, no failure, no missed record"; exit 1
