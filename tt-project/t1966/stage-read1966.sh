#!/bin/bash
# Task 1966: word errors, extra words, loudness on yyz2-c31u02 (CPU only). bash stage-read1966.sh <name> <label=rows.jsonl=wavdir>...   (paths on this host; wav dirs copied over)
set -eu
N=$1; shift
K=/home/smarton/fasth3/tt-metal/tt-project; H=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1735/t1966r; D=/home/smarton/fasth3/data/t1966
ssh -o BatchMode=yes $H "mkdir -p $R/$N"
rsync -a -e "ssh -o BatchMode=yes" $K/t1966/read1966.py $K/t1959/whose1959.py $H:$R/
rsync -a -e "ssh -o BatchMode=yes" /home/smarton/fasth3/data/t1942/in/voiceB-ref.wav $H:$R/
args=""; i=0
for s in "$@"; do
  IFS== read -r label rows wavd <<<"$s"; i=$((i+1))
  ssh -o BatchMode=yes $H "mkdir -p $R/$N/w$i"
  rsync -a -e "ssh -o BatchMode=yes" "$rows" $H:$R/$N/rows$i.jsonl
  rsync -a -e "ssh -o BatchMode=yes" "$wavd/" $H:$R/$N/w$i/
  args="$args $label=$R/$N/rows$i.jsonl=$R/$N/w$i"
done
ssh -o BatchMode=yes $H "cd /mnt/raid/smarton/fasth3-t1735 && nice -n 19 venv/bin/python -I $R/read1966.py $R/voiceB-ref.wav $R/$N/read.jsonl $args > $R/$N/read.log 2>&1; tail -n 2 $R/$N/read.log | cut -c1-300"
mkdir -p $D/rows; rsync -a -e "ssh -o BatchMode=yes" $H:$R/$N/read.jsonl $H:$R/$N/read.log $D/rows/ --rename 2>/dev/null || true
scp -q -o BatchMode=yes $H:$R/$N/read.jsonl $D/rows/read-$N.jsonl; scp -q -o BatchMode=yes $H:$R/$N/read.log $D/rows/read-$N.log
echo staged-read
