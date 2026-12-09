#!/bin/bash
# job1603.sh <ON label> <OFF label> <tok>...   on the CPU host, in the folder cpu1603.sh staged (RD)
# Task 1603's CPU work off blx04: look1603.sh's rows, pair1603.sh's pair clip with its first-pass numbers, the stills and
# the by-eye sheets (eye1603.py) of one ON/OFF label pair. Every process through cpu19 (nice 19, 8 CPUs).
# Reads $RD/out/<label>/, writes only $RD/$RES/. A rerun skips what is there. Last line: JOB1603 DONE rc=<n>.
set -u
RD=${RD:-/mnt/raid/smarton/fasth3-t1603}; RES=${RES:-res}
[ $# -ge 3 ] || { echo "usage: job1603.sh <ON label> <OFF label> <tok>..."; exit 2; }
ON=$1; OFF=$2; shift 2
export PATH=/mnt/raid/smarton/ttproject-cache/ffmpeg/bin:$PATH
PY=/mnt/raid/smarton/fasth3-checks/venv/bin/python
T=$RD/tt-project; CPU=$T/t1603/cpu/cpu19; O=$RD/$RES
export LOOK_T=$T LOOK_PY=$PY LOOK_CPU=$CPU LOOK_CHAT=$RD/chat-run LOOK_FR=$RD/frames LOOK_OUT=$RD/out LOOK_DST=$O
export T1603_T=$T T1603_PY=$PY T1603_CPU=$CPU T1603_ROOT=$RD/out
mkdir -p $O/stills $O/look/eye-1603 || exit 3
cd $T/t1603 || exit 2
rc=0
echo "job start $(date -u '+%F %T') UTC on $(hostname), load $(cut -d' ' -f1-3 /proc/loadavg): $ON $OFF $*"
bash look1603.sh $ON $OFF "$@"; r=$?; echo "look rc $r"; [ $r = 0 ] || rc=1
for tok in "$@"; do
  bash pair1603.sh $ON $OFF $tok $O; r=$?; echo "pair $tok rc $r"; [ $r = 0 ] || rc=1
  P=$O/pair-$tok.mp4
  if [ -s $P ] && [ ! -s $O/stills/crop-$tok-f120.jpg ]; then
    n=$(ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 $P); last=$((n-1))
    $CPU ffmpeg -v error -y -i $P -vf "select='eq(n,0)+eq(n,8)+eq(n,24)+eq(n,120)+eq(n,$last)',scale=1600:-2" -vsync 0 -q:v 3 $O/stills/still-$tok-%d.jpg </dev/null
    $CPU ffmpeg -v error -y -i $P -filter_complex "[0:v]select='eq(n,120)',split[a][b];[a]crop=640:360:(iw/2-640)/2:(ih/2-360)/2[c1];[b]crop=640:360:iw/2+(iw/2-640)/2:(ih/2-360)/2[c2];[c1][c2]hstack" -vsync 0 -frames:v 1 -q:v 2 $O/stills/crop-$tok-f120.jpg </dev/null
    echo "stills $tok rc $?"
  fi
  $CPU $PY -I eye1603.py $RD/out $ON $OFF $tok $O/look/eye-1603; r=$?; echo "eye $tok rc $r"; [ $r = 0 ] || rc=1
done
echo "JOB1603 DONE rc=$rc $(date -u '+%F %T') UTC, load $(cut -d' ' -f1-3 /proc/loadavg)"
