#!/bin/bash
# Task 2028: reads and wav pairs on yyz2-c31u02 (CPU only, nice 19). bash stage-read2028.sh <name> <rate> [--pair n=a,b]... <label>=<file.npy|file.wav>...
# Copies the files over, runs read2028.py there, brings read.jsonl, raw/ and pairs/ back to /home/smarton/fasth3/data/t2028/reads/<name>/.
# The reader stops after READ2028_TIMEOUT seconds (200 if unset). Speech models run only there, never on blx04.
# Far folder: /mnt/raid/smarton/fasth3-t1735/t2028/ on yyz2-c31u02 (the reader and, per <name>, its inputs and results).
set -eu
N=$1; RATE=$2; shift 2
K=/home/smarton/fasth3/tt-metal/tt-project/t2028; H=yyz2-c31u02; B=/mnt/raid/smarton/fasth3-t1735; R=$B/t2028/$N; D=/home/smarton/fasth3/data/t2028/reads/$N
S="ssh -o BatchMode=yes -o ConnectTimeout=12"
$S $H "mkdir -p $R/in"
rsync -a -e "$S" $K/read2028.py $H:$B/t2028/
args=""
while [ $# -gt 0 ]; do
  case "$1" in
    --pair) args="$args --pair $2"; shift 2;;
    *=remote:*) args="$args ${1%%=*}=${1#*=remote:}"; shift;;
    *) l=${1%%=*}; f=${1#*=}; e=${f##*.}; rsync -a -e "$S" "$f" $H:$R/in/$l.$e; args="$args $l=$R/in/$l.$e"; shift;;
  esac
done
$S $H "cd $B && nice -n 19 timeout ${READ2028_TIMEOUT:-200} venv/bin/python -I $B/t2028/read2028.py $R $RATE $args > $R/read.log 2>&1; echo rc=\$? >> $R/read.log; tail -n 2 $R/read.log | cut -c1-200"
mkdir -p $D
rsync -a -e "$S" --exclude in/ $H:$R/ $D/
echo "staged-read $N: $(grep -c '^ROW ' $D/read.log) rows, $(ls $D/pairs 2>/dev/null | wc -l) pair files"
