#!/bin/bash
# cpuread1785.sh <lx|hf>: first picture read of a cell of task 1785 from its mp4 clips on yyz2-c31u02's CPUs (nice 19,
# 4 threads), for when the lane box's CPU hold is late. Same reader as the box read (read1785.py clips), but with no
# frames.yuv there: R3 is then taken from the decoded mp4 by table1785.py and labelled so. Rows: read/cpupic-<proc>.jsonl.
set -uo pipefail
M=${1:?lx or hf}; HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd $HERE/../.. && pwd)
D=/home/smarton/fasth3/data/ref-cells-base; H=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1735; R6=/mnt/raid/smarton/fasth3-t1785
PIC=/home/smarton/fasth3/data/exabox/stage-b03u08-1210T085607
S="ssh -o BatchMode=yes -o ConnectTimeout=15"
case $M in lx) A=lx-vid; TITLE="LightX2V first + last: twin against the cell with a video clip as reference" ;; hf) A=hf-va; TITLE="HyperFlow first + last: twin against the cell with voice A as reference" ;; *) exit 2 ;; esac
mkdir -p $D/read/tools; rc=0
git -C $ROOT show origin/ltx-rt:models/tt_dit/tests/models/ltx/tools/h3_clip_measures.py > $D/read/tools/h3_clip_measures.py || exit 1
$S $H "mkdir -p $R6/work $R6/clips $R6/tools $R6/in" || exit 1
rsync -a --timeout=120 -e "$S" $HERE/read1785.py $ROOT/tt-project/t1760/read1760.py $H:$R6/ || exit 1
rsync -a --timeout=120 -e "$S" $D/read/tools/h3_clip_measures.py $H:$R6/tools/ || exit 1
rsync -a --timeout=300 -e "$S" $PIC/ex4-first.png $PIC/ex4-last.png $D/in/t1761-va-s42.mp4 $H:$R6/in/ || exit 1
for L in $A-ref $A-fl; do
  ls $D/media/$L/clips/*.mp4 > /dev/null 2>&1 || { echo "cpuread: no clips of $L here yet"; rc=1; continue; }
  $S $H "mkdir -p $R6/clips/$L/clips $R6/clips/$L/wav" || { rc=1; continue; }
  ttp copy -- rsync -a --timeout=600 -e "$S" $D/media/$L/clips/ $H:$R6/clips/$L/clips/ || { rc=1; continue; }
  rsync -a --timeout=300 -e "$S" $D/media/$L/wav/ $H:$R6/clips/$L/wav/ || rc=1
  $S $H "cd $R6/work && export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 && flock -n $R6/work/cpuread-$L.lock nice -n 19 $R/venv/bin/python -I $R6/read1785.py clips $R6/tools $R6/clips/$L $R6/in/ex4-first.png $R6/in/ex4-last.png $R6/work/cpupic-$L.jsonl $R6/work/stills-$L" 2>&1 | cut -c1-400 || rc=1
  rsync -a --timeout=120 -e "$S" $H:$R6/work/cpupic-$L.jsonl $D/read/cpupic-$L.jsonl || rc=1
done
REF=-
if [ $M = lx ]; then
  $S $H "cd $R6/work && nice -n 19 $R/venv/bin/python -I $R6/read1785.py refvid $R6/in/t1761-va-s42.mp4 18 73 $R6/work/ref" 2>&1 | cut -c1-300 && REF=$R6/work/ref || rc=1
fi
$S $H "cd $R6/work && nice -n 19 $R/venv/bin/python -I $R6/read1785.py sheet '$TITLE' $R6/in/ex4-first.png $R6/in/ex4-last.png $REF $R6/work/stills-$A-fl $R6/work/stills-$A-ref $R6/work/cpusheet-$M.jpg" 2>&1 | cut -c1-300 || rc=1
rsync -a --timeout=300 -e "$S" $H:$R6/work/cpusheet-$M.jpg $D/read/cpusheet-$M.jpg || rc=1
echo "CPUREAD1785 END $M rc=$rc $(date '+%H:%M:%S %Z')"
exit $rc
