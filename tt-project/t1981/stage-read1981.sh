#!/bin/bash
# Task 1981: reads and wav pairs on yyz2-c31u02 (CPU only, nice 19). bash stage-read1981.sh <name> <rate> [--pair n=a,b]... <label>=<file.npy>...
# Copies the .npy files over, runs read1981.py there, brings read.jsonl, raw/ and pairs/ back to /home/smarton/fasth3/data/t1981/reads/<name>/.
set -eu
N=$1; RATE=$2; shift 2
K=/home/smarton/fasth3/tt-metal/tt-project/t1981; H=yyz2-c31u02; B=/mnt/raid/smarton/fasth3-t1735; R=$B/t1981/$N; D=/home/smarton/fasth3/data/t1981/reads/$N
S="ssh -o BatchMode=yes -o ConnectTimeout=12"
$S $H "mkdir -p $R/in"
rsync -a -e "$S" $K/read1981.py $H:$B/t1981/
args=""
while [ $# -gt 0 ]; do
  case "$1" in
    --pair) args="$args --pair $2"; shift 2;;
    *=remote:*) args="$args ${1%%=*}=${1#*=remote:}"; shift;;
    *) l=${1%%=*}; f=${1#*=}; e=${f##*.}; rsync -a -e "$S" "$f" $H:$R/in/$l.$e; args="$args $l=$R/in/$l.$e"; shift;;
  esac
done
$S $H "cd $B && nice -n 19 venv/bin/python -I $B/t1981/read1981.py $R $RATE $args > $R/read.log 2>&1; echo rc=\$? >> $R/read.log; tail -n 2 $R/read.log | cut -c1-200"
mkdir -p $D
rsync -a -e "$S" --exclude in/ $H:$R/ $D/
echo "staged-read $N: $(grep -c '^ROW ' $D/read.log) rows, $(ls $D/pairs 2>/dev/null | wc -l) pair files"
