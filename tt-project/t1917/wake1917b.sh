#!/bin/bash
# task 1917: wake probe after run 7574. It follows the running jobs, not a text: the three row watchers
# (t1917-fw2-r3, -r4, -twin in run 7574), the copy job of R3's state (run 7547) and the three CPU runs.
# wake1917b.sh <cap, unix seconds>   exit 0 = wake (and the line says why), 1 = not yet. Read-only, one short ssh a box.
# An event the next run has handled is switched off with: touch /home/smarton/fasth3/private/t1917/wake-state-b/seen-<event>
set -u
cd /home/smarton/fasth3/tt-metal || exit 0
CAP=${1:-0}; P=/home/smarton/fasth3/private/t1917; D=/home/smarton/fasth3/data/t1917; ST=$P/wake-state-b
R=tt-project/state/runs; mkdir -p $ST
[ "$CAP" -gt 0 ] && [ "$(date +%s)" -ge "$CAP" ] && { echo "task 1917: the time cap of the wait is reached"; exit 0; }
ev() { [ ! -e $ST/seen-$1 ]; }  # ev NAME: true while the event is not switched off
for s in r3 r4 twin; do
  rc=$R/7574/t1917-fw2-$s.rc; st=$R/7574/t1917-fw2-$s.started
  if [ -e $rc ]; then
    c=$(tr -dc 0-9 < $rc)  # run 7581: a watcher that ended with 0 has posted its rows itself; only an error wakes
    [ "$c" != 0 ] && ev rc-$s && { echo "task 1917: row watcher $s ended with $c (an error: its log in $R/7574)"; exit 0; }
  elif [ -s $st ] && [ ! -d /proc/$(tr -dc 0-9 < $st) ]; then
    ev dead-$s && { echo "task 1917: row watcher $s is gone with no exit code"; exit 0; }
  fi
done
r4b=$R/7581/t1917-r4b  # the detached sender of R4's fed-in device job (sendr4b.sh): waits for watcher r4, sends job r4b, posts the row
if [ -e $r4b.rc ]; then
  c=$(tr -dc 0-9 < $r4b.rc)
  [ "$c" != 0 ] && ev rc-r4b && { echo "task 1917: the sender of R4's fed-in device job ended with $c (4 no forward files, 5 watcher r4 failed, 6 the device job failed, 7 no row from the compare, 75 the wait ran out): its log $r4b.log"; exit 0; }
elif [ -s $r4b.started ] && [ ! -d /proc/$(tr -dc 0-9 < $r4b.started) ]; then
  ev dead-r4b && { echo "task 1917: the sender of R4's fed-in device job is gone with no exit code"; exit 0; }
fi
for s in r5a r5b r5c sheetw; do  # run 7596: the senders of R5's and fl243's device jobs (sendr5.sh a|b|c; one that ended with 0 has posted its row itself) and the sheet waiter (sheetwait1917.sh)
  x=$R/7596/t1917-$s
  if [ -e $x.rc ]; then
    c=$(tr -dc 0-9 < $x.rc)
    [ "$c" != 0 ] && ev rc-$s && { echo "task 1917: sender $s (sendr5.sh) ended with $c (4 a file is missing, 6 the device job failed, 7 no row from the compare, 75 the wait ran out): its log $x.log"; exit 0; }
  elif [ -s $x.started ] && [ ! -d /proc/$(tr -dc 0-9 < $x.started) ]; then
    ev dead-$s && { echo "task 1917: sender $s is gone with no exit code"; exit 0; }
  fi
done
# the table wake: R3's four forwards are posted (watcher r3 ended), R4's fed-in sender has ended and the sheet waiter has ended (0: the sheet has its half-precision column)
[ -e $R/7574/t1917-fw2-r3.rc ] && [ -e $r4b.rc ] && [ -e $R/7596/t1917-sheetw.rc ] && ev table && { echo "task 1917: R3's watcher and R4's fed-in sender have ended (r3 $(tr -dc 0-9 < $R/7574/t1917-fw2-r3.rc), r4b $(tr -dc 0-9 < $r4b.rc)) and the sheet has its third column: the rows table is due"; exit 0; }
r5=$R/7581/t1917-r5-start  # the detached start-and-watch job of R5 + fl243 on yyz2-d35u02 (r5start1917.sh; the run starts 23:30 PST 12-14)
if [ -e $r5.rc ]; then
  [ "$(tr -dc 0-9 < $r5.rc)" != 0 ] && ev rc-r5 && { echo "task 1917: the R5 job on yyz2-d35u02 ended with $(tr -dc 0-9 < $r5.rc) (0: R5's half-precision row is posted and fl243's forward-1 file is here, the device jobs are due; 20 to 24: no start there, R5 follows R3's cores; other: its log)"; exit 0; }
elif [ -s $r5.started ] && [ ! -d /proc/$(tr -dc 0-9 < $r5.started) ]; then
  ev dead-r5 && { echo "task 1917: the watcher of the R5 job is gone with no exit code"; exit 0; }
fi
[ -e $P/note-fw-twin-forward1.txt ] && ev twin1 && { echo "task 1917: the half-precision bar of R4 has its forward-1 row"; exit 0; }
[ -e $R/7547/t1917-mir-r3b3.rc ] && ev mir-r3 && { echo "task 1917: the copy job of R3's state ended with $(cat $R/7547/t1917-mir-r3b3.rc)"; exit 0; }
te=$R/7574/t1917-te-bf16b  # watcher started again 18:55 PST (the first one took the launch ssh timeout for a failed launch); the authors' text encoder alone in bfloat16 (te1917.sh, order of 18:35 PST 12-14)
if [ -e $te.rc ]; then
  ev te && { echo "task 1917: the text encoder's half-precision run ended with $(tr -dc 0-9 < $te.rc) (0: embeds.pt is on the project host and its rows are due; 76: stopped by its slice timer, times note sent)"; exit 0; }
elif [ -s $te.started ] && [ ! -d /proc/$(tr -dc 0-9 < $te.started) ]; then
  ev dead-te && { echo "task 1917: the watcher of the text-encoder run is gone with no exit code"; exit 0; }
fi
# run 7596: yyz2-c21u08 at load 52 took 10.3 s for one ssh, so 8 s read as down three times (a false wake at 21:08 PST): 25 s to connect, 5 misses in a row
probe() {  # probe TAG ALIAS PROGRESS-FILE STALE-SECONDS: one word into $ST/TAG.now
  o=$(timeout 45 ssh -o BatchMode=yes -o ConnectTimeout=25 $2 "stat -c %Y $3 2>/dev/null || echo 0; date +%s" 2>/dev/null | tr '\n' ' ')
  set -- $1 $2 $3 $4 $o
  if [ -z "${6:-}" ]; then echo down > $ST/$1.now
  elif [ "$5" != 0 ] && [ $(( $6 - $5 )) -gt $4 ]; then echo stale > $ST/$1.now
  else echo ok > $ST/$1.now; fi
}
# a run whose forward 4 is on the project host has ended: its progress file is no longer read
[ -s $D/r3/forward03.pt ] || probe r3 yyz2-c21u08 /mnt/raid/smarton/fasth3-c21u08/cpu1917/ref-lxr-fl-s44-bf16/progress.jsonl 900 &
[ -s $D/r4/forward03.pt ] || probe r4 yyz2-d26u08 /home/smarton/fasth3-t1917/ref-fl107-s42-fp32/progress.jsonl 900 &
[ -s $D/r4h/forward03.pt ] || probe twin yyz2-c31u02 /mnt/raid/smarton/fasth3-t1917/cpu1917/ref-fl107-s42-bf16/progress.jsonl 3600 &
wait
for t in r3 r4 twin; do
  [ -s $D/$( [ $t = twin ] && echo r4h || echo $t )/forward03.pt ] && continue
  w=$(cat $ST/$t.now 2>/dev/null)
  case $w in
    stale) ev stale-$t && { echo "task 1917: CPU run $t saved no block for too long (ended, or its box restarted)"; exit 0; } ;;
    down) c=$(( $(cat $ST/$t.down 2>/dev/null || echo 0) + 1 )); echo $c > $ST/$t.down
          [ $c -ge 5 ] && ev down-$t && { echo "task 1917: the box of CPU run $t did not answer on $c probes in a row"; exit 0; } ;;
    *) echo 0 > $ST/$t.down ;;
  esac
done
echo "task 1917: waiting on its row watchers, R4's fed-in sender and the CPU runs (R3 forward 4 about 02:55 PST 12-15)"
exit 1
