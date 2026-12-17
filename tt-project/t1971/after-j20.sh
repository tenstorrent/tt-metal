#!/bin/bash
# after-j20.sh: the mechanical read of lane job j20 of task 1971 (seeds 45-50 of fl10p4 and st6; no model run needed):
# per cell the pair file, the CPU read + side-by-side sheets on yyz2-c31u02 (off left, on right, the difference
# beneath; after-job.sh's form, no VBench list: the two lines need none), then seeds1971.py applies the written lines
# into /home/smarton/fasth3/data/t1971/c21-j20.verdict.txt. Safe to rerun: a cell with rows is skipped.
set -u
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t1971
D=/home/smarton/fasth3/data/t1971
O=$D/out/c21-j20
PY=$ROOT/python_env/bin/python
PIC=${T1971_PICTURE:-/home/smarton/fasth3/data/t1912/in/home.png}
SHEETS=/home/smarton/fasth3/private/lcm-device-step-cells
[ -d "$O" ] || { echo "after-j20: no $O"; exit 1; }
[ -f "$PIC" ] || { echo "after-j20: no picture $PIC"; exit 1; }
rc=0
for cell in fl10p4x st6x; do
  R=$D/read/$cell
  if [ -s $R/rows-$cell.jsonl ]; then echo "after-j20: $cell already read"; continue; fi
  ls $O/clip-$cell-off-s*.mp4 > /dev/null 2>&1 || { echo "after-j20: no clips of $cell"; rc=1; continue; }
  mkdir -p $R $SHEETS/$cell
  $ROOT/tt-project/harness/bin/fasth3-cpu $PY $T/pairs1971.py $O $cell-off $cell-on $R --picture $PIC --name $cell \
    || { echo "after-j20: pairs failed for $cell"; rc=1; continue; }
  $ROOT/tt-project/harness/bin/ttp lock --cpu yyz2-c31u02 -- bash $T/stage-pic1971.sh $cell \
    $R/pairs-$cell-off-$cell-on.tsv $R $SHEETS/$cell off on "LCM step on host - off (=0)" "LCM step on device - on (unset)" diff \
    || { echo "after-j20: read failed for $cell"; rc=1; }
done
python3 $T/seeds1971.py $O > $D/c21-j20.verdict.txt 2>&1 || rc=1
echo "after-j20 done rc=$rc"
exit $rc
