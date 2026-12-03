#!/bin/sh
# Task 1200: wait for the second-seed jobs (e42, d42), the twins and their reads. Read only, model-free.
# Exit 0 once chain a, chain b and the reads watcher have all ended, or once the deadline passed; else 1.
cd /home/smarton/fasth3/tt-metal || exit 2
R=tt-project/state/runs; T=tt-project/harness/bin/ttp
O=/home/smarton/fasth3/private/sulphur3/hf8-cause
DEADLINE=1796331600   # 13:00 PST 12-03
$T detach --check $R/4474/chain1200.rc >/dev/null 2>&1; a=$?
$T detach --check $R/4474/chaintw1200.rc >/dev/null 2>&1; b=$?
$T detach --check $R/4510/reads1200.rc >/dev/null 2>&1; c=$?
n=$(ls $O/read/*.done 2>/dev/null | wc -l)
cmp=no; [ -s $O/authors-vs-device.txt ] && cmp=yes
if [ "$a" != 1 ] && [ "$b" != 1 ] && [ "$c" != 1 ]; then
  echo "t1200: chains ended (a=$a b=$b reads=$c), reads done $n, ranking file $cmp"; exit 0
fi
if [ "$(date +%s)" -ge "$DEADLINE" ]; then
  echo "t1200: deadline 13:00 PST passed with a chain still running (a=$a b=$b reads=$c), reads done $n, ranking file $cmp"; exit 0
fi
echo "t1200: waiting on blx04 jobs of the second seed and the twins (a=$a b=$b reads=$c; 1 = running), reads done $n, ranking file $cmp"
exit 1
