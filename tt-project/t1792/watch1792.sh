#!/bin/bash
# watch1792.sh [DEADLINE_EPOCH]   (task 1792)
# The wait on the authors' CPU renders on yyz2-c21u08, with no model run. Each 5 minutes one read-only ssh reads how
# many forwards each reference folder has and whether it is DONE. Then:
#   - a forward more than last time: one `ttp progress report result` line (the obligations stay on time)
#   - a reference DONE whose rows are not made yet: rows1792.sh cmp and small under the box's cpu lock, clips here;
#     then the marker rows/<case>.made (a model run reads the rows and writes rows/<case>.read)
#   - the box's render queue ended with another rc than 0: the marker rows/queue.failed
# Run 7194: also the 4-step text control in bfloat16 (rows/text4bf16f2, rows/text4bf16), and the lock fallback.
# It ends when all four cases and the bf16 control have rows, when the queue failed, or at the deadline (default 05:00 PST 12-14).
# Start: ttp detach watch1792 --idle-ok "waits on the authors' CPU renders on yyz2-c21u08" -- bash tt-project/t1792/watch1792.sh
# The wake's probe: tt-project/t1792/probe1792.sh. Nothing here opens a device.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1792; D=/home/smarton/fasth3/data/flash-authors-ref
A=yyz2-c21u08; TB=/mnt/raid/smarton/fasth3-t1792; TTP=$R/tt-project/harness/bin/ttp
DEADLINE=${1:-1797253200}
mkdir -p $D/rows
say() { echo "watch1792 $(TZ=America/Los_Angeles date +%H:%M:%S) PST: $*"; }
# A CPU-only step never waits over 5 minutes behind a device job that holds the box's lock (update 21:20 PST 12-13):
# then it runs without the lock (the steps run at nice 19 on the box and touch no device).
locked() { $TTP lock --cpu --timeout 300 $A -- "$@"; local rc=$?; [ $rc = 75 ] || return $rc; say "the lock of $A was busy for 5 min: without the lock (update 21:20 PST): $*" >&2; "$@"; }
refdir() { case $1 in text) echo ref-text-s42 ;; fl) echo ref-fl-s42 ;; text4) echo ref-text-s42-f4 ;; fl4) echo ref-fl-s42-f4 ;; esac; }
last=$(cat $D/rows/watch.state 2> /dev/null || true)
while :; do
  [ "$(date +%s)" -lt "$DEADLINE" ] || { say "deadline reached"; exit 4; }
  now=$(timeout 25 ssh -n -o BatchMode=yes -o ConnectTimeout=12 $A "cd $TB && for c in text:ref-text-s42 fl:ref-fl-s42 text4:ref-text-s42-f4 fl4:ref-fl-s42-f4; do r=\${c#*:}; echo \"\${c%%:*} \$(ls \$r/forward*.pt 2> /dev/null | wc -l) \$(ls \$r/DONE 2> /dev/null | wc -l)\"; done; echo \"text4bf16 \$(ls ref-text-s42-f4-bf16/forward??.pt 2> /dev/null | wc -l) \$( { ls ref-text-s42-f4-bf16/DONE; grep 'end text f4 bf16' detach/queue.log; } 2> /dev/null | wc -l)\"; echo \"queue \$(cat detach/queue.rc 2> /dev/null | head -c 20 || true)\"" 2> /dev/null) || now=""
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
      locked bash $X/rows1792.sh cmp $c > $D/rows/$c-watch.log 2>&1; rc1=$?
      [ $rc1 != 75 ] || { say "cmp $c: the box's lock is busy, next round"; continue; }
      locked bash $X/rows1792.sh small $c >> $D/rows/$c-watch.log 2>&1; rc2=$?
      [ $rc2 != 75 ] || { say "small $c: the box's lock is busy, next round"; continue; }
      bash $X/rows1792.sh clips $c >> $D/rows/$c-watch.log 2>&1; rc3=$?
      echo "cmp rc $rc1, small rc $rc2, clips rc $rc3" > $D/rows/$c.made
      say "rows of $c: cmp rc $rc1, small rc $rc2, clips rc $rc3"
      $TTP progress report result --key t1792-rows-$c "rows of $c against the authors' reference made (cmp rc $rc1, small rc $rc2, clips rc $rc3)" > /dev/null 2>&1 || true
    done
    # the 4-step text control in bfloat16 (mid1792.sh on the box): against its float32 twin once forward 2 is saved
    # (rows/text4bf16f2) and when the control has ended (rows/text4bf16), over the forwards both have
    bn=$(echo "$now" | awk '$1 == "text4bf16" { print $2 }'); be=$(echo "$now" | awk '$1 == "text4bf16" { print $3 }')
    for k in f2 end; do
      case $k in f2) m=$D/rows/text4bf16f2; [ "${bn:-0}" -ge 2 ] || continue ;; end) m=$D/rows/text4bf16; [ "${be:-0}" -ge 1 ] || continue ;; esac
      [ ! -e $m.made ] || continue
      if [ "${bn:-0}" -ge 1 ]; then locked bash $X/relay1792.sh cmpref ref-text-s42-f4-bf16 ref-text-s42-f4 > $m.cmpref.txt 2>&1; echo "cmpref rc $?, $bn forwards saved" > $m.made
      else echo "the bf16 control ended with no forward saved" > $m.cmpref.txt; echo "no forward saved" > $m.made; fi
      say "bf16 control ($k): $(cat $m.made)"
    done
    q=$(echo "$now" | awk '$1 == "queue" { print $2 }')
    if [ -n "$q" ] && [ "$q" != 0 ]; then echo "queue rc $q" > $D/rows/queue.failed; say "the box's render queue ended with rc $q"; exit 5; fi
  fi
  [ -e $D/rows/text.made ] && [ -e $D/rows/fl.made ] && [ -e $D/rows/text4.made ] && [ -e $D/rows/fl4.made ] && [ -e $D/rows/text4bf16.made ] && { say "all four cases and the bf16 control have rows"; exit 0; }
  sleep 300
done
