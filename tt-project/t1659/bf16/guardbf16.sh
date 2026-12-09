#!/bin/bash
# guardbf16.sh PID: beside the bf16 forward of task 1659 (arm lxr-fl) on a box FastH3 shares. The render uses host CPUs only.
# When a process outside FastH3's own folders holds a chip file in 3 looks in a row (30 s apart), it writes the
# stop file: the rig then leaves after its next saved state (exit 75) and that state stays. Memory use of
# others is only logged. It ends when the render ends. It stops nothing itself.
T=$(cd "$(dirname "$0")/.." && pwd); P=${1:?pid of the render}
say() { echo "[guardbf16 $(date -u +%FT%TZ)] $*"; }
mine() {  # 0 when pid $1 belongs to FastH3's own folders on this box (this render, device lane 3, scoring, checks)
  local c w; c=$(tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null); w=$(readlink "/proc/$1/cwd" 2>/dev/null)
  case "$c $w" in *"/mnt/raid/smarton/fasth3-"*) return 0 ;; esac; return 1
}
chip() {  # pids, not ours, that hold a chip file
  local f p
  for f in $(find /proc/[0-9]*/fd -maxdepth 1 -lname '/dev/tenstorrent*' 2>/dev/null | cut -d/ -f3 | sort -u); do
    mine "$f" || echo "$f"
  done
}
big() { awk '/^VmRSS:/ && $2 > 6000000 {split(FILENAME, a, "/"); print a[3]}' /proc/[0-9]*/status 2>/dev/null; }
seen=""; n=0
say "start: render pid $P; chip holders outside FastH3's folders now: $(chip | tr '\n' ' ')"
while [ -d "/proc/$P" ] && grep -qa -e bf16ref1542.py -e jobbf16.sh "/proc/$P/cmdline" 2>/dev/null; do
  now=$(chip | tr '\n' ' ')
  if [ -n "$now" ] && [ "$now" = "$seen" ]; then n=$((n + 1)); else n=0; [ -n "$now" ] && n=1; fi
  seen=$now
  if [ "$n" -ge 3 ] && [ ! -e "$T/stop" ]; then
    who=$(for p in $now; do echo "$p:$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | cut -c1-80)"; done | tr '\n' ';')
    echo "chip held by others: $who" > "$T/stop"
    echo "$(date -u +%FT%TZ) stop written: $who" >> "$T/yield.txt"
    say "stop written: $who"
  fi
  # one render per host: task 1659's HyperFlow render beside this one makes this one leave after its saved state
  hf=; for c in /proc/[0-9]*/cmdline; do case "$(tr '\0' ' ' < "$c" 2> /dev/null)" in *"bin/python -I "*cpu1659/bin/ref1659.py*) hf=${c#/proc/}; hf=${hf%/cmdline}; break ;; esac; done
  if [ ! -e "$T/stop" ] && [ -n "$hf" ]; then
    echo "the HyperFlow render of task 1659 runs here (pid $hf)" > "$T/stop"
    echo "$(date -u +%FT%TZ) stop written: HyperFlow render pid $hf" >> "$T/yield.txt"; say "stop written: HyperFlow render pid $hf"
  fi
  m=$(for p in $(big); do [ "$p" = "$P" ] || mine "$p" || echo "$p"; done | tr '\n' ' ')
  [ -n "$m" ] && [ "$m" != "${lastm:-}" ] && say "memory over 6 GB held by others: $m"
  lastm=$m
  sleep 30
done
say "end: the render is gone"
