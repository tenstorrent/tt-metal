#!/bin/bash
# t1870, project host, model-free: reads the constructed reference's seconds per block after the CPU list change of
# 05:06 PST 12-14 (CPU-REF-RUN.md section 9) and notes the new end times. progress.jsonl gets one more line every 4
# blocks; block 8's line (05:12:00 PST) is the first after the change, so the line after it gives a clean rate.
# One ssh read every 2 minutes, at most 90 minutes. Read-only on the box.
R=/home/smarton/fasth3/tt-metal
OUT=/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/ref-rate.txt
T=/home/smarton/fasth3-t1870/ref-flv-s42
PB=8 PU=1797253919 # block 8's line
pst() { TZ=America/Los_Angeles date -d @"$1" +%H:%M; }
n=0
while [ $n -lt 45 ]; do
  l=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d26u08 "tail -n 1 $T/progress.jsonl" 2> /dev/null)
  set -- $(echo "$l" | python3 -I -c 'import json,sys
try:
    d=json.loads(sys.stdin.read()); print(d["forward"], d["block"], int(d["unix"]))
except Exception: print("x x x")')
  if [ "$1" = 1 ] && [ "$2" -gt "$PB" ] 2> /dev/null; then
    r=$(awk -v u="$3" -v pu="$PU" -v b="$2" -v pb="$PB" 'BEGIN{printf "%.1f", (u-pu)/(b-pb)}')
    f1=$(awk -v r="$r" -v b="$2" -v u="$3" 'BEGIN{printf "%d", u + (50 - b) * r}')
    f2=$(awk -v r="$r" -v f="$f1" 'BEGIN{printf "%d", f + 50 * r}')
    line="task #1870 constructed reference, measured over blocks $PB to $2 of forward 1: $(printf %.0f "$r") s a block after the CPU list change (1086 before, plan 430-490); block $2 of 50 at $(pst "$3") PST; forward 1 ends about $(pst "$f1") PST, forward 2 about $(pst "$f2") PST ($(TZ=America/Los_Angeles date -d @"$f2" +%m-%d))."
    echo "$line" | tee -a "$OUT"
    "$R/tt-project/harness/bin/ttp" note "$line" > /dev/null 2>&1 || echo "note not sent" >> "$OUT"
    exit 0
  elif [ "$1" != 1 ] && [ "$1" != x ]; then echo "forward $1 already: nothing to estimate" >> "$OUT"; exit 0
  fi
  n=$((n + 1)); sleep 120
done
echo "no clean rate within 90 minutes" >> "$OUT"; exit 0
