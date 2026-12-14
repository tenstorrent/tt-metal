#!/bin/bash
# Task 1902, on the project host: after the broker job of tag $1 (default loc1) ended, fetch its rows and logs (no tensors) to /home/smarton/fasth3/data/t1902/<tag>, then print the compact read.
set -u
R=/home/smarton/fasth3/tt-metal
TAG=${1:-loc1}
D=/home/smarton/fasth3/data/t1902/$TAG
Q=/mnt/raid/smarton/fasth3-d30u08/t1902
mkdir -p "$D"
L=$R/tt-project/t1902/broker
# `send.sh run` collects by itself when the job ends (box-hours row, <tag>.rec); collect here only if it did not
if [ ! -s "$L/$TAG.rec" ] && [ -s "$L/$TAG.job" ]; then
  bash $R/tt-project/harness/templates/broker-box/send.sh collect yyz2-d30u08 1902 "$TAG" \
    "task 1902: voice encoder layer taps, 60800 samples, encoder only" > "$D/collect.txt" 2>&1
  echo "collect rc $?: $(tail -n 1 "$D/collect.txt" | cut -c1-200)"
fi
echo "rec: $(head -n 1 "$L/$TAG.rec" 2> /dev/null)"
timeout 120 rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=12" --exclude 't/' "yyz2-d30u08:$Q/out/$TAG/" "$D/" || echo "rsync rc $?"
id=$(cat $R/tt-project/t1902/broker/$TAG.job 2> /dev/null || cat $R/tt-project/t1902/broker/$TAG.job.last 2> /dev/null)
timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "tt-device-mcp logs $id 2>&1 | tail -n 400; du -sh $Q/out/$TAG/t 2> /dev/null" > "$D/job-$id.log" 2>&1
ls "$D" | tr '\n' ' '
echo
[ -s "$D/loc.jsonl" ] && /usr/bin/python3 -I $R/tt-project/t1902/read1902.py "$D/loc.jsonl" 2>&1 | cut -c1-420 | head -n 90
