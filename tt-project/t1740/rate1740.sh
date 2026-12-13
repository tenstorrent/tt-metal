#!/bin/bash
# rate1740.sh: waits (one short read every 2 minutes, under the CPU lock) for the first forward of the LightX2V
# reference on yyz2-c31u02 to be timed, then posts the RATE note the coordinator's update of 03:22 PST 12-13 asks
# for and writes it to /home/smarton/fasth3/data/t1740/lx107/RATE.txt. Ends by itself after at most 40 reads.
cd /home/smarton/fasth3/tt-metal || exit 1
O=/home/smarton/fasth3/data/t1740/lx107/RATE.txt; H=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1740
for i in $(seq 1 40); do
  out=$(ttp lock --cpu $H -- timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=12 $H "cat $R/state; grep -v '\"text\"' $R/out/progress.jsonl | head -n 1" 2>/dev/null)
  st=$(echo "$out" | sed -n 1p | cut -c1-40); row=$(echo "$out" | sed -n 2p)
  if [ -n "$row" ]; then
    line=$(echo "$row" | python_env/bin/python -I -c '
import json, os, sys, time
r = json.loads(sys.stdin.read()); s = float(r["seconds"]); end = float(r["unix"]) + 3 * s + 35 * 60
os.environ["TZ"] = "America/Los_Angeles"; time.tzset()
print("RATE: lx-ref first forward %.0f minutes (row %s), expected end about %s PST: 3 more forwards at that rate plus about 35 min for decode and save" % (s / 60, r.get("stage"), time.strftime("%H:%M", time.localtime(end))))')
    [ -n "$line" ] || line="RATE: lx-ref first forward is timed, row not parsed: $(echo "$row" | cut -c1-200)"
    echo "$line" > $O; ttp note "$line"; echo "posted (note rc $?): $line"; exit 0
  fi
  case "$st" in running|"") ;; *) line="RATE: lx-ref has no timed forward and its state is '$st'"; echo "$line" > $O; ttp note "$line"; echo "$line"; exit 0;; esac
  sleep 120
done
echo "no timed forward after 40 reads" > $O; exit 1
