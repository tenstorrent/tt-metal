#!/bin/bash
# task 1397: read every clip of clips.txt with joins.py (task 1394, unchanged) and with grid.py; one process at a time through fasth3-cpu.
# Writes rows-joins2.txt and probe2.txt beside this script and grid2.jsonl in the run folder given as $1. Read only on the clips.
set -u
ROOT=/home/smarton/fasth3/tt-metal
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
PY="$ROOT/python_env/bin/python3 -I"
J=$ROOT/tt-project/state/runs/5023/joins/joins.py
T=$ROOT/tt-project/t1397
OUT=$1
: > $T/rows-joins2.txt; : > $OUT/grid2.jsonl; : > $T/probe2.txt
grep -v '^#' $T/clips2.txt | while IFS='|' read -r label off path wh export; do
  label=$(echo $label); off=$(echo $off); path=$(echo $path); wh=$(echo $wh); export=$(echo "$export" | sed 's/^ *//')
  [ -f "$path" ] || { echo "MISSING $label $path"; continue; }
  OFF=$off $CPU $PY $J "$label" "$export" "$path" $wh >> $T/rows-joins2.txt 2>&1 </dev/null || echo "FAILED joins $label"
  OFF=$off $CPU $PY $T/grid.py "$label" "$path" $wh >> $OUT/grid2.jsonl 2>&1 </dev/null || echo "FAILED grid $label"
  case "$path" in
    *.yuv) echo "PROBE $label | raw yuv420p 1344x768 | bytes $(stat -c %s "$path")" >> $T/probe2.txt ;;
    *) pr=$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,profile,pix_fmt,color_range,width,height,nb_frames,bit_rate,has_b_frames,refs -of default=nw=1 "$path" </dev/null | tr '\n' ' ')
       ft=$(ffprobe -v error -select_streams v:0 -show_entries frame=pict_type -of csv=p=0 "$path" </dev/null | sort | uniq -c | tr '\n' ' ')
       x=$(grep -a -o -m1 'x264 - core [0-9]* r[0-9]* [0-9a-f]*' "$path" | head -1)
       o=$(grep -a -o -m1 'options: [ -~]*' "$path" | head -1)
       echo "PROBE $label | bytes $(stat -c %s "$path") | $pr| frames $ft| $x | $o" >> $T/probe2.txt ;;
  esac
  echo "READ $(date +%H:%M:%S) $label"
done
echo "ROWS done $(date +%H:%M:%S)"
