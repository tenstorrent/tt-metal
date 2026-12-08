#!/bin/bash
# probe1465.sh: model-free wake probe of task 1465 (read-only, seconds). Exit 0 once something this task has not read
# yet has happened: the CPU post of the served tracking shots ended (t1465/post-served.done), the chain ended an hour
# ago with no post result, or task 1463 has ended. Else one fixed line and exit 1. A wake writes what it has read into
# t1465/consumed (one word a line: served, t1463).
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1465; C=$D/consumed
has() { grep -qx "$1" "$C" 2>/dev/null; }
if ! has served; then
  if [ -s "$D/post-served.done" ]; then echo "task 1465: the served tracking-shot job and its post ended ($(cat "$D/post-served.done"))"; exit 0; fi
  if [ -n "$(find "$D/pan2.done" -mmin +60 2>/dev/null)" ]; then echo "task 1465: chain pan2 ended over an hour ago and no post result"; exit 0; fi
fi
if ! has t1463; then
  s=$(timeout 40 "$T/harness/bin/ttp" task FastH3 show 1463 2>/dev/null | sed -n 's/.*status: \([a-z_]*\).*/\1/p' | head -1)
  case "$s" in done|failed|cancelled|needs_review) echo "task 1465: task 1463 reads $s"; exit 0 ;; esac
fi
if has served; then echo "task 1465: the served part is read; waiting on task 1463's final head for the port's jobs"; exit 1; fi
echo "task 1465: waiting on blx04's broker for chain pan2 with its CPU post, and on task 1463's final head"
exit 1
