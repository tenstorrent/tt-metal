#!/bin/bash
# Task 2054: once the chain's rc file exists, run every read of NOTES.md's NEXT list and keep each output under
# /home/smarton/fasth3/data/t2054/read/. Started detached (ttp detach t2054-read --idle-ok ...): it waits on the
# broker job of the chain, then reads on CPU (the after script scores on the scorer's device route itself).
# bash read-all2054.sh <the chain's rc file>
set -u
RC=${1:?the rc file of the chain}
ROOT=/home/smarton/fasth3/tt-metal
K=$(cd "$(dirname "$0")" && pwd)
D=/home/smarton/fasth3/data/t2054
C="$ROOT/tt-project/harness/bin/fasth3-cpu $ROOT/python_env/bin/python"
mkdir -p $D/read
say() { echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S') PST $*"; }
n=0
while [ ! -e "$RC" ]; do
  n=$((n + 1))
  [ $n -le 180 ] || { say "the chain's rc file is not there after 45 min: $RC"; exit 3; }
  sleep 15
done
say "chain rc: $(cat "$RC")"
ls $D/out/j1*/done > /dev/null 2>&1 || say "no done file under $D/out/j1*: the job was cut, reading what there is"
step() {
  name=$1
  shift
  "$@" > $D/read/$name.txt 2>&1
  r=$?
  say "$name rc=$r, $(wc -l < $D/read/$name.txt) lines -> $D/read/$name.txt"
}
step secs $C $K/secs2054.py
step text $C $K/text2054.py
step seam $C $K/seam2054.py
step after-off bash $K/after2054.sh off
step after-ov64 bash $K/after2054.sh ov64
say "reads done"
