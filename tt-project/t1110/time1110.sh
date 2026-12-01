#!/bin/bash
# t1110: seconds of one fp32 block (random weights) at the reference's candidate cells, one after another, 4 threads.
#   time1110.sh "<frames>x<width>x<height> ..."   e.g. "243x448x256 192x448x256 243x672x384"
# Each cell's log line set goes to /home/smarton/fasth3/data/t1110/time/<cell>.log (a finished cell is skipped).
set -u
R=/home/smarton/fasth3/tt-metal; D=$R/tt-project/t1110; O=/home/smarton/fasth3/data/t1110/time
mkdir -p "$O"
source $R/python_env/bin/activate
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=/home/smarton/fasth3/data/t1110/tmp
for c in $1; do
  IFS=x read -r f w h <<< "$c"
  [ ! -s "$O/$c.done" ] || continue
  $R/tt-project/harness/bin/fasth3-cpu python $D/ref1110.py time --pr /home/smarton/fasth3/data/t1029/src/diffusers-pr14355 \
    --tree /home/smarton/fasth3/data/t1110/tree-2c54fa19e0ee --frames "$f" --width "$w" --height "$h" \
    --threads 4 --pool 4 --variants 64:56 --text-tokens 300 > "$O/$c.log" 2>&1 && cp "$O/$c.log" "$O/$c.done"
  ttp progress report result --key "time-$c" "one-block timing at $c: $(grep -c 'attention' "$O/$c.log") lines" >/dev/null 2>&1 || true
done
