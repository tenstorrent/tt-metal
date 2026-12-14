#!/bin/bash
# guard1870.sh PID OUT: beside the float32 render of task 1870 on yyz2-d26u08 (from tt-project/t1841/guard1841.sh).
# The render uses host CPUs only. It appends one line per saved forward to rows-<arm>.txt (the wake probe reads it).
# With CHIP_STOP=1, when a process outside FastH3's own folders holds a chip file in 3 looks in a row (30 s apart),
# it writes the stop file: the rig then leaves between two forwards (exit 75) and its saved forwards stay. With
# CHIP_STOP=0 chip holders are only logged. Memory use of others is only logged. It ends when the render ends. It
# stops nothing itself.
T=$(cd "$(dirname "$0")/.." && pwd); P=${1:?pid of the render}; OUT=${2:?output folder of the render}
ROWS=$T/rows-$(basename "$OUT" | sed 's/^ref-//; s/-s42$//').txt  # rows-flv.txt
say() { echo "[guard1870 $(date -u +%FT%TZ)] $*"; }
mine() {  # 0 when pid $1 belongs to FastH3's own folders on this box
  local c w; c=$(tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null); w=$(readlink "/proc/$1/cwd" 2>/dev/null)
  case "$c $w" in *"/mnt/raid/smarton/fasth3-"* | *"/home/smarton/fasth3-"*) return 0 ;; esac; return 1
}
chip() {  # pids, not ours, that hold a chip file
  local f
  for f in $(find /proc/[0-9]*/fd -maxdepth 1 -lname '/dev/tenstorrent*' 2>/dev/null | cut -d/ -f3 | sort -u); do
    mine "$f" || echo "$f"
  done
}
big() { awk '/^VmRSS:/ && $2 > 6000000 {split(FILENAME, a, "/"); print a[3]}' /proc/[0-9]*/status 2>/dev/null; }
rows() {  # one line per saved forward, once
  local f k
  for f in "$OUT"/forward??.pt; do
    [ -e "$f" ] || continue
    k=$(basename "$f" .pt)
    grep -qs "^$k " "$ROWS" || { echo "$k saved $(date -u +%FT%TZ) $(stat -c %s "$f") bytes" >> "$ROWS"; sync "$ROWS"; }
  done
  [ -e "$OUT/DONE" ] && ! grep -qs '^DONE ' "$ROWS" && { echo "DONE $(date -u +%FT%TZ)" >> "$ROWS"; sync "$ROWS"; }
}
seen=""; n=0
say "start: render pid $P; chip holders outside FastH3's folders now: $(chip | tr '\n' ' ')"
while [ -d "/proc/$P" ] && grep -qa -e ref1870.py -e cpujob1870.sh "/proc/$P/cmdline" 2>/dev/null; do
  rows
  now=$(chip | tr '\n' ' ')
  if [ -n "$now" ] && [ "$now" = "$seen" ]; then n=$((n + 1)); else n=0; [ -n "$now" ] && n=1; fi
  seen=$now
  if [ "$n" -eq 3 ] && [ "${CHIP_STOP:-1}" = 0 ]; then say "chip held by others (logged only, CHIP_STOP=0): $now"
  elif [ "$n" -ge 3 ] && [ "${CHIP_STOP:-1}" != 0 ] && [ ! -e "$T/stop" ]; then
    who=$(for p in $now; do echo "$p:$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | cut -c1-80)"; done | tr '\n' ';')
    echo "chip held by others: $who" > "$T/stop"
    echo "$(date -u +%FT%TZ) stop written: $who" >> "$T/yield.txt"
    say "stop written: $who"
  fi
  m=$(for p in $(big); do [ "$p" = "$P" ] || mine "$p" || echo "$p"; done | tr '\n' ' ')
  [ -n "$m" ] && [ "$m" != "${lastm:-}" ] && say "memory over 6 GB held by others: $m"
  lastm=$m
  sleep 30
done
rows
say "end: the render is gone"
