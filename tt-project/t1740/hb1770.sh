#!/bin/bash
# hb1770.sh: while the authors' 243-frame render (job lxlong243b on yyz2-c31u02) runs, read its state every 50 minutes
# and record it: a counted result (`ttp progress report result`) for each new line of the render's progress.jsonl (a
# finished stage or forward), and a progress line on obligation o772 at each new line or every second round (o772
# wants evidence at least every 2 h; no model run is needed for that). Read-only on the box: one ssh a round under the
# host's CPU lock. Ends when the job's rc file exists, after 17 rounds (00:20 PST 12-14), or when the stop file exists.
# Model-free; it sends no note and starts nothing on the box.
cd /home/smarton/fasth3/tt-metal || exit 1
TTP=tt-project/harness/bin/ttp; H=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1740
STOP=/home/smarton/fasth3/data/t1740/lx243/hb.stop; seen=1
for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17; do
  sleep 3000
  [ -e $STOP ] && { echo "stop file: end"; exit 0; }
  line=$($TTP lock --cpu $H -- timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 $H "if [ -e $R/detach/lxlong243b.rc ]; then echo ended rc \$(head -c 8 $R/detach/lxlong243b.rc), \$(wc -l < $R/out-n243/progress.jsonl) progress lines; else echo running, \$(wc -l < $R/out-n243/progress.jsonl) progress lines, last \$(tail -1 $R/out-n243/progress.jsonl | cut -c1-120); fi" 2>/dev/null | tail -1 | tr -d '"' | cut -c1-200)
  now=$(TZ=America/Los_Angeles date +%H:%M)
  n=$(echo "$line" | sed -n 's/.* \([0-9][0-9]*\) progress lines.*/\1/p'); new=0
  if [ -n "$n" ] && [ "$n" -gt "$seen" ]; then
    new=1; seen=$n
    $TTP progress report result --key t1770-lx243 "$now PST: render lxlong243b on $H: $line" 2>&1 | cut -c1-200
  fi
  [ -n "$line" ] || line="state not read this round (ssh or lock busy)"
  echo "$now PST: $line"
  if [ $new = 1 ] || [ $((i % 2)) = 0 ]; then
    $TTP obligation --task 1770 progress o772 "$now PST, model-free check of the authors' 243-frame render lxlong243b on $H (started 08:23 PST 12-13): $line; its read against the 2.0 bar follows when it ends" 2>&1 | cut -c1-200
  fi
  case "$line" in ended*) exit 0;; esac
done
