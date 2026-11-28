#!/bin/bash
# t990: the mechanical tail after chain990c (ch6: HyperFlow 6 s camera pairs, job 207; cb6: base H3 camera pairs), run
# detached (ttp detach after990c --idle-ok ... -- bash t990/after990c.sh <the chain's rc file>): waits for the rc file
# (at most 150 min), then pairs, scores, the base clips alone, own-mask re-score, the pictures for a look at every
# camera pair, sheet rebuilt. CPU work goes through fasth3-cpu (one at a time, cores 16-23).
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t990; S=/home/smarton/fasth3/private/background-stability
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; RC=${1:?the rc file of chain990c}
cd $P || exit 1
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
sheet() {
  echo "$1" > $D/STATUS
  TZ=America/Los_Angeles nice -n 19 taskset -c 16-23 $PY t990/sheet990.py > $D/sheet.log 2>&1 || echo "sheet failed"
}
n=0
while [ ! -e $RC ]; do sleep 60; n=$((n + 1)); [ $n -lt 150 ] || break; done
echo "chain990c rc: $(cat $RC 2>/dev/null || echo none after 150 min) $(now)"
nice -n 19 $PY t990/cells990.py > $D/cells.log 2>&1 || echo "cells990 failed"
$P/harness/bin/fasth3-cpu bash t990/score990.sh > $D/score-after-c.log 2>&1 || echo "score990 failed"
ls $D/out/base-*/full_*.mp4 > $D/look/one-base.list 2>/dev/null
bash t990/one990.sh $D/look/one-base.list > $D/look/one-base.log 2>&1
sheet "scoring the last pairs again ($(now))"
nice -n 19 $PY t990/flag990.py flag3 && [ -s $D/own/flag3.pairs ] &&
  { $P/harness/bin/fasth3-cpu $PY t990/bgstab.py --pairs $D/own/flag3.pairs --out $D/own/flag3.jsonl --viz $S/img > $D/own/flag3.log 2>&1 || echo "own flag3 failed"; }
for l in $(cat $D/rows/*.t990-cam-t2v-6s.jsonl 2>/dev/null | $PY -c 'import json,sys
for x in sys.stdin:
    try: print(json.loads(x)["label"])
    except (ValueError, KeyError): pass' | sort -u); do
  $P/harness/bin/fasth3-cpu $PY t990/look990.py $l > /dev/null 2>&1 && echo "look: $l" || echo "look failed: $l"
done
sheet "all rows scored ($(now))"
echo "after990c finished $(now)"
