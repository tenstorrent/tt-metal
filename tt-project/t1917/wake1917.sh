#!/bin/bash
# task 1917, the wait of run 7547 (retry_when): exit 0 = wake a run, 1 = not yet. Read-only but for one small state file.
# Wakes when (a) the three row watchers ended (j2 rows, R3 forward-1 row, R4 forward-1 row), (b) a CPU run stopped
# saving blocks (ended, or its box restarted) or its box does not answer on 3 probes in a row, (c) the time cap.
# wake1917.sh [<cap as unix seconds>]
CAP=${1:-1797303000}
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs; ST=/home/smarton/fasth3/private/t1917/wake-state; mkdir -p $ST
[ "$(date +%s)" -ge "$CAP" ] && { echo "task 1917: the time cap of the wait is reached"; exit 0; }
n=0; for f in $R/7547/t1917-j2r.rc $R/7531/t1917-r3row.rc $R/7547/t1917-r4row2.rc; do [ -e $f ] && n=$((n + 1)); done
[ $n -ge 3 ] && { echo "task 1917: the three row watchers ended"; exit 0; }
[ -e $R/7547/t1917-twintime.rc ] && [ "$(tr -dc 0-9 < $R/7547/t1917-twintime.rc)" != 0 ] && { echo "task 1917: the twin's time watcher ended with $(cat $R/7547/t1917-twintime.rc)"; exit 0; }
[ -e $R/7547/t1917-mir-r3b3.rc ] && { echo "task 1917: the copy job of R3's state ended with $(cat $R/7547/t1917-mir-r3b3.rc)"; exit 0; }
[ "$(date +%s)" -ge 1797297900 ] && [ ! -s /home/smarton/fasth3/data/t1917/mirror/r3b/block-ckpt.at ] && { echo "task 1917: no whole copy of R3's block state on the project host by 17:25 PST"; exit 0; }
probe() {  # probe TAG ALIAS PROGRESS-FILE STALE-SECONDS: prints one word into $ST/TAG.now
  o=$(timeout 15 ssh -o BatchMode=yes -o ConnectTimeout=8 $2 "stat -c %Y $3 2>/dev/null || echo 0; date +%s" 2>/dev/null | tr '\n' ' ')
  set -- $1 $2 $3 $4 $o
  if [ -z "${6:-}" ]; then echo down > $ST/$1.now
  elif [ "$5" != 0 ] && [ $(( $6 - $5 )) -gt $4 ]; then echo stale > $ST/$1.now
  else echo ok > $ST/$1.now; fi
}
probe r3b yyz2-c21u08 /mnt/raid/smarton/fasth3-c21u08/cpu1917/ref-lxr-fl-s44-bf16/progress.jsonl 900 &
probe r4fp32 yyz2-d26u08 /home/smarton/fasth3-t1917/ref-fl107-s42-fp32/progress.jsonl 900 &
probe r4bf16 yyz2-c31u02 /mnt/raid/smarton/fasth3-t1917/cpu1917/ref-fl107-s42-bf16/progress.jsonl 3600 &
wait
for t in r3b r4fp32 r4bf16; do
  w=$(cat $ST/$t.now 2>/dev/null)
  case $w in
    stale) echo "task 1917: CPU run $t saved no block for too long (ended, or its box restarted)"; exit 0 ;;
    down) c=$(( $(cat $ST/$t.down 2>/dev/null || echo 0) + 1 )); echo $c > $ST/$t.down
          [ $c -ge 3 ] && { echo "task 1917: the box of CPU run $t did not answer on $c probes in a row"; exit 0; } ;;
    *) echo 0 > $ST/$t.down ;;
  esac
done
echo "task 1917: waiting for the rows of j2, R3 forward 1 and R4 forward 1 (CPU runs on three boxes, the yyz2-d30u08 broker)"
exit 1
