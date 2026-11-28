#!/bin/bash
# t990: the mechanical tail, run detached (ttp detach after990 --idle-ok ... -- bash t990/after990.sh <run folder>).
# 1) pairs outside dense's spread scored again in the arm's own mask, sheet rebuilt; 2) waits for the render chains
# (their .rc files in the run folder, at most 90 min); 3) pairs of the new clips, the base clips alone, own-mask
# re-score of what is outside, sheet rebuilt. CPU work goes through fasth3-cpu (one at a time, cores 16-23).
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t990; S=/home/smarton/fasth3/private/background-stability
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; RUN=${1:?run folder}
cd $P || exit 1
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
own() {
  nice -n 19 $PY t990/flag990.py "$@" || return
  [ -s $D/own/$1.pairs ] || return 0
  $P/harness/bin/fasth3-cpu $PY t990/bgstab.py --pairs $D/own/$1.pairs --out $D/own/$1.jsonl --viz $S/img > $D/own/$1.log 2>&1 || echo "own $1 failed"
}
sheet() {
  echo "$1" > $D/STATUS
  TZ=America/Los_Angeles nice -n 19 taskset -c 16-23 $PY t990/sheet990.py > $D/sheet.log 2>&1 || echo "sheet failed"
}
own flag1 sol-mystic-i2v-8 sol-mystic-r2v-8
sheet "renders still running (6 s Sol arm, 10 s dense and Sol): rows below are partial ($(now))"
echo "step 1 done $(now)"
n=0
while [ ! -e $RUN/chain990a.rc ] || [ ! -e $RUN/chain990b.rc ]; do sleep 60; n=$((n + 1)); [ $n -lt 90 ] || break; done
echo "chains ended or 90 min passed $(now)"
nice -n 19 $PY t990/cells990.py > $D/cells.log 2>&1 || echo "cells990 failed"
$P/harness/bin/fasth3-cpu bash t990/score990.sh > $D/score-after.log 2>&1 || echo "score990 failed"
ls $D/out/base-*/full_*.mp4 > $D/look/one-base.list 2>/dev/null
bash t990/one990.sh $D/look/one-base.list > $D/look/one-base.log 2>&1
sheet "scoring the last pairs again ($(now))"
own flag2
sheet "all rows scored ($(now))"
echo "after990 finished $(now)"
