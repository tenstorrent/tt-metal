#!/bin/bash
# t1029 wake probe (read only): exit 0 when a step this task waits on has ended, a forward wrote no line
# for 25 minutes (a block takes about 3 with the pinning loop), the pinning loop ended while a forward
# still runs, or all logs went silent for 90 minutes, else 1. One argument: what was judged already
# (none | tf2). Forward 3 from the device input runs beside forward 2 since 11:00 PST 11-30 (job tf3now of
# run 3833); the driver go1029n picks up tf3/tf3.json and writes tf23.ready.
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs
D=/home/smarton/fasth3/data/t1029
seen=${1:-none}
echo "t1029 waits for the forward-2 check (tf2/tf2.json, job tf2now of run 3824) and the forward-3 check (tf3/tf3.json, job tf3now of run 3833; then tf23.ready by driver go1029n of run 3794); judged so far: $seen"
[ -e $D/tf23.ready ] && { echo "tf23.ready is there"; exit 0; }
[ "$seen" = none ] && [ -s $D/tf2/tf2.json ] && { echo "tf2.json is there"; exit 0; }
[ -e $R/3794/go1029n.rc ] && { echo "the driver ended: rc $(cat $R/3794/go1029n.rc)"; exit 0; }
[ -d /proc/397477 ] || { echo "the driver's process is gone"; exit 0; }
if [ -e $R/3824/tf2now.rc ] && [ "$(cat $R/3824/tf2now.rc)" != 0 ]; then echo "tf2now failed: rc $(cat $R/3824/tf2now.rc)"; exit 0; fi
if [ -e $R/3833/tf3now.rc ] && [ "$(cat $R/3833/tf3now.rc)" != 0 ]; then echo "tf3now failed: rc $(cat $R/3833/tf3now.rc)"; exit 0; fi
t0=$(date +%s)
for k in "2 $R/3824/tf2now.log" "3 $R/3833/tf3now.log"; do
  set -- $k
  m=$(cat $D/tf$1/exabox.active 2>/dev/null)
  if [ -n "$m" ] && [ -d "/proc/$m" ] && [ ! -s $D/tf$1/tf$1.json ] && [ $(( t0 - $(stat -c %Y $2 2>/dev/null || echo $t0) )) -gt 1500 ]; then
    echo "forward $1 wrote no line for 25 minutes"; exit 0
  fi
done
if [ -e $R/3833/pin1029.rc ] && { grep -qs ref1029 /proc/2479465/cmdline || grep -qs ref1029 /proc/4029830/cmdline; }; then
  echo "the pinning loop ended (rc $(cat $R/3833/pin1029.rc)) while a forward still runs"; exit 0
fi
new=$(stat -c %Y $R/3794/go1029n.log $R/3824/tf2now.log $R/3824/hb1029.log $R/3833/tf3now.log $R/3833/hb3.log 2>/dev/null | sort -n | tail -1)
[ $(( t0 - ${new:-0} )) -gt 5400 ] && { echo "no log line for 90 minutes"; exit 0; }
exit 1
