#!/bin/bash
# t1870, project host, model-free: reads the constructed reference's seconds per block after the CPU list change of
# 05:06 PST 12-14 (CPU-REF-RUN.md section 9) and notes the new end times. One ssh read every 2 minutes, at most 90
# minutes; a rough figure at the first new block line, the clean one from the line after it. Read-only on the box.
R=/home/smarton/fasth3/tt-metal
OUT=/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/ref-rate.txt
T=/home/smarton/fasth3-t1870/ref-flv-s42
CH=1797253589 B0=4 U0=1797251165 OLD=1085.6 # the change's time; block 4's line; seconds per block before
pst() { TZ=America/Los_Angeles date -d @"$1" +%H:%M; }
say() { # say <label> <seconds per block> <block> <unix of that block>
  local f1 f2 line
  f1=$(awk -v r="$2" -v b="$3" -v u="$4" 'BEGIN{printf "%d", u + (50 - b) * r}')
  f2=$(awk -v r="$2" -v f="$f1" 'BEGIN{printf "%d", f + 50 * r}')
  line="task #1870 constructed reference, $1: $(printf %.0f "$2") s a block after the CPU list change (1086 before, plan 430-490); at block $3 of 50 of forward 1 at $(pst "$4") PST; forward 1 ends about $(pst "$f1") PST, forward 2 about $(pst "$f2") PST ($(TZ=America/Los_Angeles date -d @"$f2" +%m-%d))."
  echo "$line" | tee -a "$OUT"
  "$R/tt-project/harness/bin/ttp" note "$line" > /dev/null 2>&1 || echo "note not sent" >> "$OUT"
}
PB=$B0 PU=$U0 n=0
while [ $n -lt 45 ]; do
  l=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d26u08 "cat $T/progress.jsonl" 2> /dev/null)
  set -- $(echo "$l" | python3 -I -c 'import json,sys
try:
    d=json.loads(sys.stdin.read()); print(d["forward"], d["block"], int(d["unix"]))
except Exception: print("x x x")')
  if [ "$1" = 1 ] && [ "$2" -gt "$PB" ] 2> /dev/null; then
    if [ "$PB" = "$B0" ]; then # first new line: the stretch holds old-rate time up to the change
      r=$(awk -v u="$3" -v c=$CH -v b="$2" -v b0=$B0 -v u0=$U0 -v o=$OLD 'BEGIN{d=(b-b0)-(c-u0)/o; if (d<0.2) d=0.2; printf "%.1f", (u-c)/d}')
      say "rough (first line after the change)" "$r" "$2" "$3"
    else
      r=$(awk -v u="$3" -v pu="$PU" -v b="$2" -v pb="$PB" 'BEGIN{printf "%.1f", (u-pu)/(b-pb)}')
      say "measured over blocks $PB to $2" "$r" "$2" "$3"; exit 0
    fi
    PB=$2 PU=$3
  elif [ "$1" != 1 ] && [ "$1" != x ]; then echo "forward $1 already: nothing to estimate" >> "$OUT"; exit 0
  fi
  n=$((n + 1)); sleep 120
done
echo "no clean rate within 90 minutes" >> "$OUT"; exit 0
