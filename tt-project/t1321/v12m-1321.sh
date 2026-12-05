#!/bin/bash
# v12m-1321.sh [<premerge rc file>]: task 1321, the adapter v1.2 arm from the CPU-merged state. blx04 job 739 showed
# that converting base + v1.2 and writing the 63 G leaf does not fit one 600 s job (cut while writing), so:
#   1. wait for premerge1321.sh's merged.json (the merge runs as its own ttp detach job on 4 CPUs);
#   2. host check of the new driver branch, CPU only: pytest collect of the driver copy, the input check, and the
#      driver's own reader over the merged files; no job is submitted unless all three pass (exit 23);
#   3. chain v12: at most 2 jobs of 600 s (the job converts from the merged state, writes no leaf, renders seeds
#      44, 42, 43; a second job renders what the clock cut, at the price of one more conversion);
#   4. the CPU chain (exports, rows, tables, decisions, pages with the 'raw v1.2' column).
# Exit: 21 no merged state, 23 host check failed, 22 the jobs left clips missing, else after1321.sh's.
set -o pipefail
D=/home/smarton/fasth3/tt-metal/tt-project/t1321; R=/home/smarton/fasth3/data/t1321; M=$R/merged-v12/merged.json
PLAN=ex4s-n243-f4-a-s44,ex4s-n243-f4-a-s42,ex4s-n243-f4-a-s43
RC=${1:-}; n=0
while [ ! -s $M ]; do
  [ -z "$RC" ] || [ ! -s "$RC" ] || { sleep 5; [ -s $M ] && break; echo "V12M the merge ended rc=$(cat $RC) without merged.json"; exit 21; }
  n=$((n + 1)); [ $n -le 180 ] || { echo "V12M no merged.json after 60 minutes"; exit 21; }
  sleep 20
done
echo "V12M merged state ready at $(TZ=America/Los_Angeles date '+%H:%M PST'): $(python3 -I -B -c 'import json,sys; m=json.load(open(sys.argv[1])); print(m["keys"], "tensors,", m["merged"], "targets,", len(m["files"]), "files,", m["times"])' $M)"
SHA=$(cat $R/tree-1f60777b73a1/COMMIT)
bash $D/run1321.sh $SHA lxh12 check $PLAN - || { echo "V12M host check failed: inputs"; exit 23; }
T1205_COLLECT=1 bash $D/run1321.sh $SHA lxh12 570 $PLAN - 2>&1 | tail -6 || { echo "V12M host check failed: collect"; exit 23; }
T1205_COLLECT=2 bash $D/run1321.sh $SHA lxh12 570 $PLAN - 2>&1 | grep -E "T1321|Error|error|Traceback" | tail -6 | grep "T1321 reader ok" \
  || { echo "V12M host check failed: the reader"; exit 23; }
ttp note "task 1321: base + adapter v1.2 merged on the CPU and the driver's host check passed (collect, inputs, the reader over the merged files); the v1.2 render job goes to the blx04 broker now" || true
EXPECT_G=1.2 bash $D/chain1321.sh v12 lxh12 $PLAN - 2
echo "V12M chain v12 ended rc=$? at $(TZ=America/Los_Angeles date '+%H:%M PST')"
[ -e $R/out/lxh12/done ] || { echo "V12M the v1.2 clips are not all kept: $(ls $R/out/lxh12/lxh12-*.json 2>/dev/null | wc -l) of 3"; exit 22; }
echo 0 > $D/v12.all
bash $D/after1321.sh $D/v12.all
