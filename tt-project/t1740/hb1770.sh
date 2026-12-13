#!/bin/bash
# hb1770.sh: while the authors' 243-frame render (job lxlong243b on yyz2-c31u02) runs, record its state as progress on
# obligation o772 every 105 minutes (o772 wants evidence at least every 2 h; no model run is needed for that).
# Read-only on the box: one ssh a round under the host's CPU lock. Ends when the job's rc file exists, after 8 rounds
# (00:10 PST 12-14), or when the stop file exists. Model-free; it sends no note and starts nothing on the box.
cd /home/smarton/fasth3/tt-metal || exit 1
TTP=tt-project/harness/bin/ttp; H=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1740
STOP=/home/smarton/fasth3/data/t1740/lx243/hb.stop
for i in 1 2 3 4 5 6 7 8; do
  sleep 6300
  [ -e $STOP ] && { echo "stop file: end"; exit 0; }
  line=$($TTP lock --cpu $H -- timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 $H "if [ -e $R/detach/lxlong243b.rc ]; then echo ended rc \$(head -c 8 $R/detach/lxlong243b.rc); else echo running, \$(wc -l < $R/out-n243/progress.jsonl) progress lines, last \$(tail -1 $R/out-n243/progress.jsonl | cut -c1-120); fi" 2>/dev/null | tail -1 | tr -d '"' | cut -c1-200)
  now=$(TZ=America/Los_Angeles date +%H:%M)
  [ -n "$line" ] || line="state not read this round (ssh or lock busy)"
  echo "$now PST: $line"
  $TTP obligation --task 1770 progress o772 "$now PST, model-free check of the authors' 243-frame render lxlong243b on yyz2-c31u02 (started 08:23 PST 12-13): $line; its read against the 2.0 bar follows when it ends" 2>&1 | cut -c1-200
  case "$line" in ended*) exit 0;; esac
done
