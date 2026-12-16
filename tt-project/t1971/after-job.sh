#!/bin/bash
# after-job.sh jN: the mechanical read of one finished blx04 job of task 1971 (no model run needed):
# per off/on cell with exports: pair file, CPU read + sheet on yyz2-c31u02 (one after another); then the
# device-backend VBench list of the job's exported clips. Safe to rerun: a cell with rows is skipped,
# fasth3-score skips scored clips.
set -u
J=$1
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t1971
D=/home/smarton/fasth3/data/t1971
O=$D/out/$J
PY=$ROOT/python_env/bin/python
exec 9> $D/after-$J.lock; flock 9  # one read of a job at a time (an early read of the finished cells, then the rest)
PIC=${T1971_PICTURE:-/home/smarton/fasth3/data/t1912/in/home.png}
SHEETS=/home/smarton/fasth3/private/lcm-device-step-cells
[ -d "$O" ] || { echo "after-job: no $O"; exit 1; }
[ -f "$PIC" ] || { echo "after-job: no picture $PIC"; exit 1; }
rc=0
mkdir -p $D/score
LIST=$D/score/list-$J.txt
: > $LIST.new
for c in $(ls $O | sed -n 's/^clip-\(.*\)-s[0-9]*\.mp4$/\1/p' | sort -u); do
  for f in $O/clip-$c-s*.mp4; do
    s=${f##*-s}; s=${s%.mp4}
    echo "$f t1971-$J-$c-s$s - $D/score/$J-$c-s$s.log" >> $LIST.new
  done
done
mv $LIST.new $LIST
for cell in $(ls $O | sed -n 's/^clip-\(.*\)-off-s[0-9]*\.mp4$/\1/p' | sort -u); do
  R=$D/read/$cell
  if [ -s $R/rows-$cell.jsonl ]; then echo "after-job: $cell already read"; continue; fi
  mkdir -p $R $SHEETS/$cell
  $ROOT/tt-project/harness/bin/fasth3-cpu $PY $T/pairs1971.py $O $cell-off $cell-on $R --picture $PIC --name $cell \
    || { echo "after-job: pairs failed for $cell"; rc=1; continue; }
  $ROOT/tt-project/harness/bin/ttp lock --cpu yyz2-c31u02 -- bash $T/stage-pic1971.sh $cell \
    $R/pairs-$cell-off-$cell-on.tsv $R $SHEETS/$cell off on "LCM step on host - off" "LCM step on device - on" diff \
    || { echo "after-job: read failed for $cell"; rc=1; }
done
if [ -s $LIST ]; then
  $ROOT/tt-project/harness/bin/fasth3-score --list $LIST; s=$?  # CPU route since 11:36 PST 12-16: yyz2-c21u08 (device backend) is down
  echo "CPU-scored: yyz2-c21u08 down" > $D/read/cpu-scored-$J.txt
  echo "after-job: score exit $s"; [ $s -eq 0 ] || rc=$s
fi
# the written lines applied mechanically and the seconds table, as files the next run reads
for cell in $(ls $O | sed -n 's/^clip-\(.*\)-off-s[0-9]*\.mp4$/\1/p' | sort -u); do
  [ -s $D/read/$cell/rows-$cell.jsonl ] && python3 $T/judge1971.py $cell > $D/read/$cell/judge-$cell.txt 2>&1
done
python3 $T/secs1971.py $O/clips.jsonl > $D/read/secs-$J.txt 2>&1
echo "after-job $J done rc=$rc"
exit $rc
