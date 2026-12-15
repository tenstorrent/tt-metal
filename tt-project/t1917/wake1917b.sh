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
    ev rc-$s && { echo "task 1917: row watcher $s ended with $(tr -dc 0-9 < $rc) (r4 ended with 0: the fed-in device job of R4 is due)"; exit 0; }
  elif [ -s $st ] && [ ! -d /proc/$(tr -dc 0-9 < $st) ]; then
    ev dead-$s && { echo "task 1917: row watcher $s is gone with no exit code"; exit 0; }
  fi
done
r5=$R/7581/t1917-r5-start  # the detached start-and-watch job of R5 + fl243 on yyz2-d35u02 (r5start1917.sh; the run starts 23:30 PST 12-14)
if [ -e $r5.rc ]; then
  ev rc-r5 && { echo "task 1917: the R5 job on yyz2-d35u02 ended with $(tr -dc 0-9 < $r5.rc) (0: R5's half-precision row is posted and fl243's forward-1 file is here, the device jobs are due; 20 to 24: no start there, R5 follows R3's cores; other: its log)"; exit 0; }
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
probe() {  # probe TAG ALIAS PROGRESS-FILE STALE-SECONDS: one word into $ST/TAG.now
  o=$(timeout 15 ssh -o BatchMode=yes -o ConnectTimeout=8 $2 "stat -c %Y $3 2>/dev/null || echo 0; date +%s" 2>/dev/null | tr '\n' ' ')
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
          [ $c -ge 3 ] && ev down-$t && { echo "task 1917: the box of CPU run $t did not answer on $c probes in a row"; exit 0; } ;;
    *) echo 0 > $ST/$t.down ;;
  esac
done
echo "task 1917: waiting on its three row watchers and CPU runs (R4 fp32 forwards 2 to 4, the R4 half-precision bar's forward 1, R3 forwards 2 to 4)"
exit 1
