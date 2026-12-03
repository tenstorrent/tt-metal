#!/bin/sh
# wait-flips.sh: the model-free probe of task #1200's wait on the flips (run in the project root).
# wait-flips.sh [N]: N flips (default 3) are enough.
# exit 0: N of the flips f1-f3 are posted and read, or chain a or the reads watcher has ended or is gone (wake and look);
# exit 1: still waiting. Reads files and the live state of the two detached drivers; changes nothing.
O=/home/smarton/fasth3/private/sulphur3/hf8-cause/read; R=tt-project/state/runs; T=tt-project/harness/bin/ttp
n=$(ls $O/f1.done $O/f2.done $O/f3.done 2>/dev/null | wc -l)
need=${1:-3}
if [ "$n" -ge "$need" ]; then echo "t1200: $n of 3 flips are read (waited for $need)"; exit 0; fi
$T detach --check $R/4474/chain1200.rc >/dev/null 2>&1; a=$?
[ $a = 1 ] || { echo "t1200: chain a ended or is gone (check rc $a) with $n of 3 flips read"; exit 0; }
$T detach --check $R/4510/reads1200.rc >/dev/null 2>&1; b=$?
[ $b = 1 ] || { echo "t1200: the reads watcher ended or is gone (check rc $b) with $n of 3 flips read"; exit 0; }
echo "t1200: waits on blx04 for flips f1-f3 and their reads ($n of 3 read; $(grep -c '^s3hf\.f[123]: clip ' tt-project/t1200/s3hfc.results) posted)"; exit 1
