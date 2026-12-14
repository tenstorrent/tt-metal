#!/bin/bash
# watch1792.sh [DEADLINE_EPOCH]   (task 1792)
# The wait on the authors' CPU renders on yyz2-c21u08, with no model run. Each 5 minutes one read-only ssh reads how
# many forwards each reference folder has and whether it is DONE. Then:
#   - a forward more than last time: one `ttp progress report result` line (the obligations stay on time)
#   - a reference DONE whose rows are not made yet: rows1792.sh cmp and small under the box's cpu lock, clips here;
#     then the marker rows/<case>.made (a model run reads the rows and writes rows/<case>.read)
#   - the box's render queue ended with another rc than 0: the marker rows/queue.failed
# It ends when all four cases have rows, when the queue failed, or at the deadline (default 05:00 PST 12-14).
# Start: ttp detach watch1792 --idle-ok "waits on the authors' CPU renders on yyz2-c21u08" -- bash tt-project/t1792/watch1792.sh
# The wake's probe: tt-project/t1792/probe1792.sh. Nothing here opens a device.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1792; D=/home/smarton/fasth3/data/flash-authors-ref
A=yyz2-c21u08; TB=/mnt/raid/smarton/fasth3-t1792; TTP=$R/tt-project/harness/bin/ttp
DEADLINE=${1:-1797253200}
mkdir -p $D/rows
say() { echo "watch1792 $(TZ=America/Los_Angeles date +%H:%M:%S) PST: $*"; }
refdir() { case $1 in text) echo ref-text-s42 ;; fl) echo ref-fl-s42 ;; text4) echo ref-text-s42-f4 ;; fl4) echo ref-fl-s42-f4 ;; esac; }
last=$(cat $D/rows/watch.state 2> /dev/null || true)
while :; do
  [ "$(date +%s)" -lt "$DEADLINE" ] || { say "deadline reached"; exit 4; }
  now=$(timeout 25 ssh -n -o BatchMode=yes -o ConnectTimeout=12 $A "cd $TB && for c in text:ref-text-s42 fl:ref-fl-s42 text4:ref-text-s42-f4 fl4:ref-fl-s42-f4; do r=\${c#*:}; echo \"\${c%%:*} \$(ls \$r/forward*.pt 2> /dev/null | wc -l) \$(ls \$r/DONE 2> /dev/null | wc -l)\"; done; echo \"queue \$(cat detach/queue.rc 2> /dev/null | head -c 20 || true)\"" 2> /dev/null) || now=""
  if [ -n "$now" ]; then
    line=$(echo "$now" | tr '\n' ' ')
    if [ "$line" != "$last" ]; then
      say "state: $line"
      # forwards saved over all four references: a counted result when it grew
      n=$(echo "$now" | awk '$1 != "queue" { s += $2 } END { print s + 0 }')
      p=$(echo "$last" | tr ' ' '\n' | paste - - - 2> /dev/null | awk '$1 != "queue" { s += $2 } END { print s + 0 }')
      [ "$n" -le "$p" ] || $TTP progress report result --key t1792-authors-cpu "authors' CPU reference forwards saved: $n of 20 ($line)" > /dev/null 2>&1 || true
      last=$line; echo "$line" > $D/rows/watch.state.tmp && mv $D/rows/watch.state.tmp $D/rows/watch.state
    fi
    for c in text fl text4 fl4; do
      [ ! -e $D/rows/$c.made ] || continue
      [ "$(echo "$now" | awk -v c=$c '$1 == c { print $3 }')" = 1 ] || continue
      say "reference $c is DONE: rows"
      $TTP lock --cpu --timeout 900 $A -- bash $X/rows1792.sh cmp $c > $D/rows/$c-watch.log 2>&1; rc1=$?
      [ $rc1 != 75 ] || { say "cmp $c: the box's lock is busy, next round"; continue; }
      $TTP lock --cpu --timeout 900 $A -- bash $X/rows1792.sh small $c >> $D/rows/$c-watch.log 2>&1; rc2=$?
      [ $rc2 != 75 ] || { say "small $c: the box's lock is busy, next round"; continue; }
      bash $X/rows1792.sh clips $c >> $D/rows/$c-watch.log 2>&1; rc3=$?
      echo "cmp rc $rc1, small rc $rc2, clips rc $rc3" > $D/rows/$c.made
      say "rows of $c: cmp rc $rc1, small rc $rc2, clips rc $rc3"
      $TTP progress report result --key t1792-rows-$c "rows of $c against the authors' reference made (cmp rc $rc1, small rc $rc2, clips rc $rc3)" > /dev/null 2>&1 || true
    done
    q=$(echo "$now" | awk '$1 == "queue" { print $2 }')
    if [ -n "$q" ] && [ "$q" != 0 ]; then echo "queue rc $q" > $D/rows/queue.failed; say "the box's render queue ended with rc $q"; exit 5; fi
  fi
  [ -e $D/rows/text.made ] && [ -e $D/rows/fl.made ] && [ -e $D/rows/text4.made ] && [ -e $D/rows/fl4.made ] && { say "all four cases have rows"; exit 0; }
  sleep 300
done
