#!/bin/bash
# libs1895.sh <root pid> <log file> <gate ERE> <out file>: task 1895's record of the binaries a cohort job loaded.
# After the first log line matching <gate ERE> (the warm clip's end: model loaded, kernels built) it finds the
# processes below <root pid>, takes from /proc/<pid>/maps every file mapped executable, and writes
# `<sha256>  <path>` per file, sorted by path, to <out file>, then one line `LIBS1895 ...` to <out file>.log.
# It only reads, at nice 19. It holds nothing and stops nothing.
set -u
PID=$1 LOG=$2 GATE=$3 OUT=$4
kids() { local p; for p in $(ps -o pid= --ppid "$1" 2> /dev/null); do echo "$p"; kids "$p"; done; }
while kill -0 "$PID" 2> /dev/null; do
  if grep -a -q -E "$GATE" "$LOG" 2> /dev/null; then
    ps=$(kids "$PID"); : > "$OUT.paths"
    for p in $ps; do awk '$2 ~ /x/ && $6 ~ /^\// {print $6}' /proc/$p/maps 2> /dev/null >> "$OUT.paths"; done
    sort -u "$OUT.paths" | while IFS= read -r f; do [ -f "$f" ] && nice -n 19 sha256sum "$f"; done > "$OUT.tmp" 2> /dev/null
    mv "$OUT.tmp" "$OUT"; rm -f "$OUT.paths"
    echo "LIBS1895 $(wc -l < "$OUT") files, list sha256 $(sha256sum < "$OUT" | cut -c1-64), pids $(echo $ps)" >> "$OUT.log"
    exit 0
  fi
  sleep 2
done
echo "LIBS1895 the job ended before the gate line: no list" >> "$OUT.log"
