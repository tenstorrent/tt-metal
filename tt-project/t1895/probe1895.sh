#!/bin/bash
# Task 1895 wait probe (read only, model-free), as of run 7734 (2026-12-15 18:30 PST). Four of the six authors' fp32
# clips are done and calibrated (ex4 s45, ex4 s46, ex5 s45, ex5 s46). Left: the two ex2 renders, each alone on a box,
# 15 threads, a state saved after every block:
#   ex2 s45 on yyz2-c31u02 (cores 6-20; remote job ref-ex2-s45y of run 7711, or ref-ex2-s45-rN after a restart)
#   ex2 s46 on yyz2-d26u08 (cores 0,3-31; remote job ref-ex2-s46r of run 7711, or ref-ex2-s46-rN after a restart)
# Their watchers, all detached on the project host; each looks at the render's own process and its newest block
# state, never at a marker file alone:
#   blockwatch (run 7684, author/blockwatch1895.sh): every 120 s the render's pid and command line and the age of its
#     newest block state; writes state/CASE/GONE and state/CASE/BLOCK-LOOK (`unix alive forwards age newest state`).
#   rewatchb-ex2s45, rewatchb-ex2s46 (run 7711, author/rewatch6367.sh): every 120 s the render, chain and job by their
#     command lines; none alive on two looks: starts the render again from its newest block state, one line in
#     state/CASE/RESTARTS.
#   blockcopy (run 7684) and copy1895b (run 7675): copy the block and forward states here, sha256 checked.
#   calwatch3 (run 7711, author/calib1895c.sh watch): calibrates each clip that ends (rows/CASE/eps.json) and records
#     the progress line of obligation o937 about every 110 min.
#   finalwait (run 7675, author/final1895c.sh wait): once all six are calibrated, the freeze and the six case records
#     on yyz2-c21u08 (rows/final/FINAL.txt).
#   rate1895 (run 7734, author/rate1895.sh): every 20 min the seconds a computed block of each render against its
#     time before 18:00 PST 12-15; over 115 % on two looks in a row: one ROWS note (state/CASE/RATE.log, RATE-NOTED).
# What follows the wait: the final step's end wakes the task; that run reads rows/final/FINAL.txt and sends the
# A-R rows to ltx-rt-mac.
# exit 0 (wake) when: a case has a FAILED file; a render is GONE; a restart waiter made a start not yet read
# (RESTARTS longer than RESTARTS.seen) or has ended before the clip's DONE; a watcher is dead; a look of the block
# watcher is over 30 min old while the render has no DONE; the calibration watch has ended and the final step does not run; the final step has
# ended; or the clock reaches the epoch $1. exit 1 while none of these. An ssh that fails counts as still running.
ROOT=/home/smarton/fasth3/tt-metal
R=$ROOT/tt-project/state/runs
D=/mnt/raid/smarton/fasth3-t1895/detach
L=/home/smarton/fasth3/data/t1895-author/rows
S=/home/smarton/fasth3/data/t1895-author/state
TTP=$ROOT/tt-project/harness/bin/ttp
OPEN="ex2-s45 ex2-s46"
f=$(ls $L/*/FAILED 2>/dev/null | tr '\n' ' ')
if [ -n "$f" ]; then echo "task 1895: a calibration or render step failed: $f"; exit 0; fi
g=$(cat $S/*/GONE 2>/dev/null | tr '\n' ';' | cut -c1-400)
if [ -n "$g" ]; then echo "task 1895: a render is gone (the restart waiter starts it again by itself; check that one copy runs): $g"; exit 0; fi
for c in $OPEN; do
  [ -e "$L/$c/eps.json" ] && continue
  n=0; [ -e $S/$c/RESTARTS ] && n=$(wc -l < $S/$c/RESTARTS)
  m=0; [ -e $S/$c/RESTARTS.seen ] && m=$(wc -l < $S/$c/RESTARTS.seen)
  if [ "$n" -gt "$m" ]; then echo "task 1895: the restart waiter started $c again ($n starts, $m read): read state/$c/RESTARTS, check that exactly one render runs, record the restart, then cp RESTARTS RESTARTS.seen"; exit 0; fi
  # after the clip's DONE the block watcher looks no more; the restart waiter marks DONE with rewatch.done
  if [ -s $S/$c/BLOCK-LOOK ] && [ ! -e $S/$c/rewatch.done ]; then
    t=$(cut -d' ' -f1 $S/$c/BLOCK-LOOK); case "$t" in ''|*[!0-9]*) t=0 ;; esac
    if [ $(( $(date +%s) - t )) -gt 1800 ]; then echo "task 1895: the block watcher's last look at $c is over 30 min old: read blockwatch.log of run 7684 and the box"; exit 0; fi
  fi
done
for j in 7684/blockwatch 7684/blockcopy 7734/rate1895; do
  timeout 40 "$TTP" detach --check "$R/$j.rc" >/dev/null 2>&1; rc=$?
  if [ $rc -ne 0 ] && [ $rc -ne 1 ] && [ $rc -ne 255 ] && [ $rc -ne 124 ]; then echo "task 1895: the job $j is dead (check rc $rc): start its script in author/ again"; exit 0; fi
done
for c in $OPEN; do
  [ -e "$L/$c/eps.json" ] && continue
  [ -e $S/$c/rewatch.done ] && continue
  j=rewatchb-$(echo $c | tr -d -)
  timeout 40 "$TTP" detach --check "$R/7711/$j.rc" >/dev/null 2>&1; rc=$?
  if [ $rc -ne 1 ] && [ $rc -ne 255 ] && [ $rc -ne 124 ]; then echo "task 1895: the restart waiter $j of run 7711 has ended (check rc $rc) before the clip's DONE: read its log, start author/rewatch6367.sh again"; exit 0; fi
done
# the calibration watch (author/calib1895c.sh watch, detached as calwatch3 of run 7711): while it runs it calibrates
# each render that ends, so a render's end wakes no model run; its own end (all its cases done, or one failed) does.
timeout 40 "$TTP" detach --check "$R/7711/calwatch3.rc" >/dev/null 2>&1; cw=$?
timeout 40 "$TTP" detach --check "$R/7675/finalwait.rc" >/dev/null 2>&1; fw=$?
# the final step (author/final1895c.sh wait, detached as finalwait) runs once all six cases are calibrated: its end wakes.
if [ -e "$R/7675/finalwait.log" ] && [ $fw -ne 1 ] && [ $fw -ne 255 ] && [ $fw -ne 124 ]; then echo "task 1895: the final step of the author rows has ended (check rc $fw): read rows/final/FINAL.txt and finalwait.log, send the rows"; exit 0; fi
if [ -e "$R/7711/calwatch3.log" ] && [ $cw -ne 1 ] && [ $cw -ne 255 ] && [ $cw -ne 124 ]; then
  if [ $cw -ne 0 ] || [ $fw -ne 1 ]; then echo "task 1895: the calibration watch has ended (check rc $cw) and the final step does not run: read calwatch3.log and rows/*/eps.json"; exit 0; fi
fi
gone=""
while read -r box run name case; do
  [ $cw -eq 1 ] && continue
  [ -e "$L/$case/eps.json" ] && continue
  [ -e "$L/$case/ENDED-SEEN" ] && continue
  [ -s "$S/$case/RESTARTS" ] && continue   # after a restart the job has another name: the waiter and the block watcher cover it
  timeout 40 "$TTP" detach --check --host "$box" --mirror "$R/$run" "$D/$name" >/dev/null 2>&1; rc=$?
  [ $rc -eq 4 ] && gone="$gone $name@$box(dead)"
  [ $rc -eq 0 ] && gone="$gone $name@$box(ended)"
done <<'LIST'
yyz2-c31u02 7711 ref-ex2-s45y ex2-s45
yyz2-d26u08 7711 ref-ex2-s46r ex2-s46
LIST
if [ -n "$gone" ]; then echo "task 1895: an author render job has ended or is dead and no calibration watch runs:$gone"; exit 0; fi
timeout 40 "$TTP" detach --check "$R/7675/copy1895b.rc" >/dev/null 2>&1; rc=$?
# rc 0: every listed render has DONE and its states are here, nothing to do
if [ $rc -ne 0 ] && [ $rc -ne 1 ] && [ $rc -ne 255 ] && [ $rc -ne 124 ]; then echo "task 1895: the per-forward copy job is dead (check rc $rc): start author/copy1895a.sh again"; exit 0; fi
if [ -n "$1" ] && [ "$(date +%s)" -ge "$1" ]; then echo "task 1895: time reached, read the renders"; exit 0; fi
echo "task 1895: waits on its two ex2 author fp32 renders (seed 45 on yyz2-c31u02, seed 46 on yyz2-d26u08), their watchers (block watcher, restart waiters, state copies, calibration watch) and the final step that follows (freeze and A-R rows)"
exit 1
