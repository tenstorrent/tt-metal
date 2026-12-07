#!/bin/bash
# Task 1436, on a Beanfield box, read-only: who else works here? One line per process that is not ours and not the weka
# client and either has a chip's device file open (CHIP, only visible for our own account) or used more than 0.3 s of
# CPU in a 3 s sample (BUSY), or reads like a tray test by its command line (LIKE). Then our render's state (OURS) and
# the load (LOAD). It sends no signal and writes nothing.
B=/home/smarton/fasth3-ref1436
snap() { awk '{c = $2; gsub(/[()]/, "", c); print FILENAME, $14 + $15, c}' /proc/[0-9]*/stat 2> /dev/null; }
snap > /dev/shm/.bflook1436.$$.a 2> /dev/null || exit 1
sleep 3
snap | awk -v A=/dev/shm/.bflook1436.$$.a 'BEGIN {while ((getline l < A) > 0) {split(l, f, " "); a[f[1]] = f[2]}} ($1 in a) && $2 - a[$1] > 30 {split($1, p, "/"); print p[3], $2 - a[$1], $3}' > /dev/shm/.bflook1436.$$.b
rm -f /dev/shm/.bflook1436.$$.a
while read -r pid ticks comm; do
  c=$(tr '\0' ' ' < /proc/$pid/cmdline 2> /dev/null | cut -c1-140)
  case "$comm $c" in weka* | *fasth3-ref1436* | *bflook1436*) continue ;; esac
  echo "BUSY $pid $(stat -c %U /proc/$pid 2> /dev/null) ticks=$ticks comm=$comm: $c"
done < /dev/shm/.bflook1436.$$.b
rm -f /dev/shm/.bflook1436.$$.b
find /proc/[0-9]*/fd -maxdepth 1 -lname '/dev/tenstorrent*' 2> /dev/null | sed 's#/proc/##; s#/fd/.*##' | sort -u | while read -r pid; do
  c=$(tr '\0' ' ' < /proc/$pid/cmdline 2> /dev/null | cut -c1-140)
  case "$c" in *fasth3-ref1436* | *weka*) continue ;; esac
  echo "CHIP $pid $(stat -c %U /proc/$pid 2> /dev/null) comm=$(cat /proc/$pid/comm 2> /dev/null): $c"
done
# LIKE: a process that is not ours whose command line reads like a tray test or chip work, busy or not (the caller keeps
# the pids of its first look as the ones that were there before)
for f in /proc/[0-9]*/cmdline; do
  c=$(tr '\0' ' ' < $f 2> /dev/null | cut -c1-140); [ -n "$c" ] || continue
  case "$c" in *fasth3-ref1436* | *bflook1436* | *weka*) continue ;; esac
  if echo "$c" | grep -qiE 'tray|smoke|pytest|tt-smi|tt_smi|ttnn|tt-metal|tt_metal|tt-burnin|burnin|quad'; then
    pid=${f#/proc/}; pid=${pid%/cmdline}
    echo "LIKE $pid $(stat -c %U /proc/$pid 2> /dev/null) comm=$(cat /proc/$pid/comm 2> /dev/null): $c"
  fi
done
d=$(cat $B/job/driver.pid 2> /dev/null)
r=$(ps -o pid= --ppid "${d:-0}" 2> /dev/null | head -n 1 | tr -d ' ')
echo "OURS driver=${d:-none}:$(ps -o stat= -p "${d:-0}" 2> /dev/null | cut -c1) render=${r:-none}:$(ps -o stat= -p "${r:-0}" 2> /dev/null | cut -c1) forwards=$(ls $B/ref/*/ 2> /dev/null | grep -c -- '-fwd-[0-9]*\.json$') done=$(ls $B/ref/*/done.json 2> /dev/null | wc -l) stop=$([ -e $B/job/stop ] && echo 1 || echo 0)"
echo "LOAD $(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ) $(hostname -s)"
