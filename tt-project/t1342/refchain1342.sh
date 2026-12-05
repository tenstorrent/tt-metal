#!/bin/bash
# Task 1342: the card's two-pass clip on CPU, piece by piece (one forward a piece) through fasth3-cpu.
# Between pieces it lets another CPU step of this task take the turn: that step touches $T/cpu.want before its own
# fasth3-cpu call and removes it after. A piece is stopped (SIGTERM to its own pid) when the box has under 60 GB left.
# exit: 0 the clip is whole; 75 stopped for memory; another code: the piece's own, after two failures in a row.
set -u
R=/home/smarton/fasth3/tt-metal
T=/home/smarton/fasth3/data/t1342
OUT=${REF1342_OUT:-$T/ref/ex4-s44-f22-card}
mkdir -p "$OUT"
n=0; bad=0; lowmem=0
while :; do
  while [ -e "$T/cpu.want" ]; do sleep 15; done
  n=$((n + 1))
  if [ -e "$OUT/cond-p2.pt" ]; then need=110; else need=240; fi
  t0=$(date +%s)
  REF1342_OUT=$OUT REF1342_NEED_GB=$need "$R/tt-project/t1342/ref1342.sh" --max-forwards 1 >> "$OUT/run.log" 2>&1 &
  pid=$!
  stopped=0
  while kill -0 "$pid" 2>/dev/null; do
    avail=$(awk '/^MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
    if [ "$avail" -lt 60 ] && tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q ref1342; then
      kill -TERM "$pid"; stopped=1
      echo "$(date -u +%FT%TZ) piece $n stopped: $avail GB available" >> "$OUT/pieces.log"
      break
    fi
    sleep 20
  done
  wait "$pid"; rc=$?
  echo "$(date -u +%FT%TZ) piece $n rc $rc in $(( $(date +%s) - t0 )) s" >> "$OUT/pieces.log"
  if [ "$stopped" = 1 ]; then echo "refchain1342: stopped for memory"; exit 75; fi
  case $rc in
    0) echo "refchain1342: clip whole after $n pieces"; exit 0 ;;
    7) bad=0; lowmem=0 ;;
    75) lowmem=$((lowmem + 1)); if [ "$lowmem" -gt 24 ]; then echo "refchain1342: no memory for 2 h"; exit 75; fi; sleep 300 ;;
    *) bad=$((bad + 1)); if [ "$bad" -ge 2 ]; then echo "refchain1342: piece failed twice, rc $rc"; exit "$rc"; fi; sleep 30 ;;
  esac
done
