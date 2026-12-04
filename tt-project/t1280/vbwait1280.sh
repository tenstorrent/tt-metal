#!/bin/bash
# vbwait1280.sh [epoch]: read-only probe for task #1280's wait on its VBench lists (E11 of arm S for ex4 and ex2, and
# the 8+3 pair's VBench row). Prints one line with what is scored. Exit 0 when every listed clip's log has its VB
# line, or all three detached list jobs have ended (their rc files exist), or the epoch given (the 2 h progress mark
# of order entry o379) is reached; exit 1 while none of these holds. Reads only; starts nothing.
ROOT=/home/smarton/fasth3/tt-metal
X=/home/smarton/fasth3/private/stream-split/euler
R=$ROOT/tt-project/state/runs
count() {  # <list file>: prints "<scored> <rows>"
  local s=0 n=0 clip tag dims log
  [ -r "$1" ] || { echo "0 0"; return; }
  while read -r clip tag dims log; do
    [ -n "$log" ] || continue
    n=$((n + 1)); grep -q '^VB ' "$log" 2>/dev/null && s=$((s + 1))
  done < "$1"
  echo "$s $n"
}
read -r a an <<< "$(count $X/rows/vb/vb-s.list)"
read -r b bn <<< "$(count $X/rows/vb/vb-s-ex2.list)"
read -r p pn <<< "$(count $X/web-8plus3/rows/vb/vb-8p3.list)"
ended=0
for f in $R/4673/vb-s-ex4.rc $R/4673/post-ex2.rc $R/4667/vb8p3.rc; do [ -e "$f" ] && ended=$((ended + 1)); done
line="task 1280 VBench: ex4 $a of $an, ex2 $b of $bn, the 8+3 pair $p of $pn clips scored; list jobs ended $ended of 3"
total=$((an + bn + pn))
if [ "$total" -gt 0 ] && [ $((a + b + p)) -eq "$total" ]; then echo "$line: all scored"; exit 0; fi
if [ "$ended" -eq 3 ]; then echo "$line: all lists ended"; exit 0; fi
if [ -n "$1" ] && [ "$(date +%s)" -ge "$1" ]; then echo "$line: progress mark reached"; exit 0; fi
echo "$line: waiting"
exit 1
