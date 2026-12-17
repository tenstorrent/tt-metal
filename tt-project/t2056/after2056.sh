#!/bin/bash
# Task 2056: what follows a finished pair job of <model>, as one detached step: the readers (read2056.sh), the judge
# (table in read/<model>/judge.txt), and the device VBench list only when no deciding line missed (the update of
# 12-16 23:50 PST), then the judge again with the VBench rows (judge-vb.txt).
#   ttp detach after<m> --step none --idle-ok "waits on the yyz2-c21u08 broker" -- bash tt-project/t2056/after2056.sh <m>
# Exit: 0 done (or a deciding miss: no scoring), 6 a reader or the judge failed, else the scorer's code (75: again later).
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
M=${1:?model}; D=/home/smarton/fasth3/data/t2056/read/$M; H=tt-project/t2056
J="timeout 300 tt-project/harness/bin/fasth3-cpu python_env/bin/python $H/judge2056.py"
if [ ! -s $D/judge.txt ] || ! grep -q '^VERDICT' $D/judge.txt; then
  bash $H/read2056.sh $M || { echo "after2056 $M: the readers failed"; exit 6; }
  $J $M > $D/judge.txt 2>&1
  grep -q '^VERDICT' $D/judge.txt || { echo "after2056 $M: the judge gave no verdict"; tail -n 5 $D/judge.txt | cut -c1-300; exit 6; }
fi
grep -E '^VERDICT|^deciding' $D/judge.txt
grep -q '^deciding miss: no' $D/judge.txt || { echo "after2056 $M: a deciding line missed: no scoring"; exit 0; }
bash $H/vblist2056.sh $M || { echo "after2056 $M: no list"; exit 6; }
tt-project/harness/bin/fasth3-score --device --list $D/vb.list; c=$?
echo "after2056 $M: scoring rc $c"
[ $c = 0 ] || exit $c
cat $D/vb/*.log > $D/vb.all
$J $M --vbench $D/vb.all > $D/judge-vb.txt 2>&1
grep -E '^\| *8 \||^VERDICT|^deciding' $D/judge-vb.txt | cut -c1-330
