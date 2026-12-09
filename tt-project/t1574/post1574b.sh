#!/bin/bash
# Task 1574, CPU only: the readers of the chain at the tip (chain1574b.sh), started detached beside it so one wake finds
# the tables. Stage A once arm x1 (head H1, text at 73728) has a completed job: time table, bytes of the unchanged cells,
# picture rows x1 against b2, VBench list, verdict -> $OUT/STAGE-A.done. Stage B once the chain is done (the spread arm
# s2): the same readers again (they skip what is there) -> $OUT/STAGE-B.done. Scoring only through fasth3-score, after
# the list of the old-base clips (vb1574) has ended; nothing on a device.
#   ttp detach post1574b --idle-ok "waits on the blx04 broker chain" -- bash tt-project/t1574/post1574b.sh <vb1574.rc>
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1574; R=/home/smarton/fasth3/data/t1526; VBRC=${1:-}
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
export T1574_OUT=$R/tip1574 T1574_OFF=flashon-b21574 T1574_H1=flashon-x1574t T1574_S=flashld-s1574b2
export T1574_LD=none-ld1574b T1574_H2=none-h21574b PYTHONDONTWRITEBYTECODE=1
OUT=$T1574_OUT; mkdir -p $OUT; L=$OUT/post1574b.log
now() { TZ=America/Toronto date '+%H:%M %Z %m-%d'; }
stage() {
  echo "stage $1 starts $(now)" >> $L
  $P/harness/bin/fasth3-cpu $PY $D/time1574.py >> $L 2>&1 || echo "FAILED time1574 (stage $1)" >> $L
  T1526_ROOT=$R $P/harness/bin/fasth3-cpu $PY $D/bytes1574b.py >> $L 2>&1 || echo "FAILED bytes1574b (stage $1)" >> $L
  bash $D/qual1574.sh >> $L 2>&1 || echo "qual1574 ended non-zero (stage $1)" >> $L
  if [ -n "$VBRC" ]; then while ! $P/harness/bin/ttp detach --check "$VBRC" > /dev/null 2>&1; do sleep 60; done; fi
  [ ! -s $OUT/vb-1574.list ] || $P/harness/bin/fasth3-score --list $OUT/vb-1574.list >> $L 2>&1 || echo "fasth3-score ended $? (stage $1)" >> $L
  $P/harness/bin/fasth3-cpu $PY $D/verdict1574.py >> $L 2>&1 || echo "FAILED verdict1574 (stage $1)" >> $L
  echo "stage $1 done $(now)" >> $L; touch $OUT/STAGE-$1.done
  $P/harness/bin/ttp progress report result --key "t1574-tip-stage-$1" "task 1574: tables of stage $1 at the tip are in $OUT" > /dev/null 2>&1 || true
}
until grep -q '^x1\.[0-9]* job=[0-9]* status=completed exit=0' $D/chain1574b.results 2>/dev/null || [ -e $D/chain1574b.done ]; do sleep 60; done
if grep -q '^x1\.[0-9]* job=[0-9]* status=completed exit=0' $D/chain1574b.results 2>/dev/null; then stage A; else echo "chain ended with no completed x1 job $(now)" >> $L; fi
until [ -e $D/chain1574b.done ]; do sleep 60; done
stage B
echo "POST1574B DONE $(now)" >> $L
