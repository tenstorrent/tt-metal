#!/bin/bash
# probe1895.sh [EPOCH]: the wake probe of task 1895 (authors' fp32 renders of ex2 seed 45 and seed 46).
# Order of 23:58 PST 12-15: one wait. exit 0 (wake) only when
#   (a) a clip is done: its calibration records are on the project host (rows/CASE/eps.json, written by calwatch3 of
#       run 7711 once the clip is copied to the rows box and calibrated), or its restart waiter saw DONE on the box
#       (state/CASE/rewatch.done) over 45 min ago and the records are still missing;
#   (b) a render's remote job is gone without its clip: the restart waiter started it again (state/CASE/RESTARTS
#       longer than RESTARTS.seen), or the waiter itself has ended without the clip, or the render's current remote
#       job has read as gone for over 15 min and the waiter has not started it again;
#   (c) the clock reaches EPOCH ($1).
# Then, once both clips are read (state/CASE/CLIP-SEEN), the end of the final step (finalwait of run 7675).
# No wake for a rate read, a load read, the age of a block look or a dead side watcher (blockwatch, blockcopy,
# rate1895, copy1895b): the woken run reads those. exit 1 while none holds; an ssh that fails counts as still running.
# The woken run marks what it has read: touch state/CASE/CLIP-SEEN for a clip, cp RESTARTS RESTARTS.seen for a restart.
# The current remote job of a case is ref-CASE-rN of run 7711 with N the number of lines in RESTARTS (before any
# restart: the name in the list below).
ROOT=/home/smarton/fasth3/tt-metal
R=$ROOT/tt-project/state/runs
D=/mnt/raid/smarton/fasth3-t1895/detach
L=/home/smarton/fasth3/data/t1895-author/rows
S=/home/smarton/fasth3/data/t1895-author/state
TTP=$ROOT/tt-project/harness/bin/ttp
now=$(date +%s)
open=0
while read -r c box first waiter; do
  [ -n "$c" ] || continue
  [ -e "$S/$c/CLIP-SEEN" ] && continue
  open=$((open + 1))
  # (a) the clip
  if [ -e "$L/$c/eps.json" ]; then echo "task 1895: the clip of $c is done and calibrated: read rows/$c/eps.json, write the times, then touch state/$c/CLIP-SEEN"; exit 0; fi
  if [ -e "$S/$c/rewatch.done" ]; then
    if [ $(( now - $(stat -c %Y "$S/$c/rewatch.done") )) -gt 2700 ]; then echo "task 1895: the clip of $c was done on $box over 45 min ago and rows/$c/eps.json is missing: read calwatch3.log of run 7711"; exit 0; fi
    continue
  fi
  # (b) the render's job is gone without its clip
  n=0; [ -e "$S/$c/RESTARTS" ] && n=$(wc -l < "$S/$c/RESTARTS")
  m=0; [ -e "$S/$c/RESTARTS.seen" ] && m=$(wc -l < "$S/$c/RESTARTS.seen")
  if [ "$n" -gt "$m" ]; then echo "task 1895: the restart waiter started $c again ($n starts, $m read): read state/$c/RESTARTS, check that exactly one render runs, record the restart, then cp RESTARTS RESTARTS.seen"; exit 0; fi
  timeout 20 "$TTP" detach --check "$R/7711/$waiter.rc" >/dev/null 2>&1; rc=$?
  if [ $rc -ne 1 ] && [ $rc -ne 255 ] && [ $rc -ne 124 ]; then echo "task 1895: the restart waiter $waiter of run 7711 has ended (check rc $rc) without the clip of $c: read its log, check the render, start author/rewatch6367.sh again"; exit 0; fi
  name=$first; [ "$n" -gt 0 ] && name=ref-$c-r$n
  timeout 25 "$TTP" detach --check --host "$box" --mirror "$R/7711" "$D/$name" >/dev/null 2>&1; rc=$?
  if [ $rc -eq 4 ]; then
    [ -e "$S/$c/JOB-GONE" ] || echo "$now $name" > "$S/$c/JOB-GONE"
    t=$(cut -d' ' -f1 "$S/$c/JOB-GONE" 2>/dev/null); case "$t" in ''|*[!0-9]*) t=$now;; esac
    if [ $(( now - t )) -gt 900 ]; then echo "task 1895: the render job $name of $c on $box has been gone for over 15 min and the waiter has not started it again: read rewatch log of run 7711 and the box, restart it the way the waiter does"; exit 0; fi
  else
    rm -f "$S/$c/JOB-GONE"
  fi
done <<'LIST'
ex2-s45 yyz2-c31u02 ref-ex2-s45y rewatchb-ex2s45
ex2-s46 yyz2-d26u08 ref-ex2-s46r rewatchb-ex2s46
LIST
if [ $open -eq 0 ]; then
  # both clips read: the final step (author/final1895c.sh wait, detached as finalwait of run 7675) ends by itself
  timeout 20 "$TTP" detach --check "$R/7675/finalwait.rc" >/dev/null 2>&1; fw=$?
  if [ $fw -ne 1 ] && [ $fw -ne 255 ] && [ $fw -ne 124 ]; then echo "task 1895: the final step of the author rows has ended (check rc $fw): read rows/final/FINAL.txt and finalwait.log, send the rows"; exit 0; fi
fi
# (c) the clock
if [ -n "$1" ] && [ "$now" -ge "$1" ]; then echo "task 1895: time reached, read the renders"; exit 0; fi
echo "task 1895: waits for a clip of ex2 seed 45 or seed 46, a restart of a render, or the time given"
exit 1
