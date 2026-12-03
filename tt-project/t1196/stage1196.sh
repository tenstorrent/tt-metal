#!/bin/bash
# stage1196.sh: task 1196's CPU read of the arms in two stages, without a model (replaces post1196.sh's one long read).
# Stage A reads what RULE.txt (a) 1 needs: attention of blocks 1, 37 and 49 of arms 1 to 3, and arm 0's blocks 1 and 37
# with their extra rows (arm 0's rows equal job 274's bit for bit, so task 1190's figures stand for its other blocks).
# Stage B reads blocks 30 to 50 only for the arms that passed (a) 1: an arm that misses (a) 1 misses (a) whatever its
# other blocks say. The reader keeps no block of a json whose block list differs, so stage B reads 1, 37 and 49 again.
# Stage B reads one arm a reader run. Each stage waits while host memory is short (cpurun1196.sh exits 75). ARMS.txt is written after each stage.
# Launch: ttp detach --idle-ok "waits on host memory" --cores 4 --mem-gb 140 stage -- bash stage1196.sh
set -uo pipefail
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1196; W=/home/smarton/fasth3/data/t1196; R=$W/out/lx.d/lx.d-c4-s42
O=/home/smarton/fasth3/private/lightx2v-text-fwd1/attention-arms
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
read_arms() {  # read_arms <spec>: the reader, again while host memory is short (at most 6 h)
  local n=0 rc
  while :; do
    rc=0; bash $D/cpurun1196.sh "$1" || rc=$?
    [ $rc = 75 ] || return $rc
    n=$((n + 1)); [ $n -le 180 ] || { echo "stage1196 $(now): host memory short for 6 h"; return 75; }
    sleep 120
  done
}
table() { python3 -I $D/read1196.py --out $O/ARMS.txt --verdicts $W/cpu-left/verdicts.json > /dev/null; }
report() { $T/harness/bin/ttp progress report result --key "$1" "$2" > /dev/null 2>&1 || true; }  # keeps obligation o413 on time

A="arm0=$R-arm0.blocks:0,36;arm1=$R-arm1.blocks:0,36,48;arm2=$R-arm2.blocks:0,36,48;arm3=$R-arm3.blocks:0,36,48"
echo "stage1196 $(now): stage A: $A"
read_arms "$A"; rc=$?
table || { echo "stage1196 $(now): the table failed after stage A"; exit 14; }
echo "stage1196 $(now): stage A reader rc $rc"; sed -n '/VERDICT PER ARM/,/^$/p' $O/ARMS.txt | cut -c1-600
report t1196-stageA "task 1196 stage A (attention of blocks 1, 37, 49 of the four arms of blx04 job 352) read on CPU, reader rc $rc: $O/ARMS.txt"
[ $rc = 0 ] || exit $rc

B=$(python3 -I - <<'PYEOF'
import json
v = json.load(open("/home/smarton/fasth3/data/t1196/cpu-left/verdicts.json"))["verdicts"]
r = "/home/smarton/fasth3/data/t1196/out/lx.d/lx.d-c4-s42"
print(";".join(f"{arm}={r}-{arm}.blocks:0,29-49" for arm in ("arm1", "arm2", "arm3") if v[arm]["a1"] is True and v[arm]["a2"] is None))
PYEOF
)
if [ -z "$B" ]; then echo "stage1196 $(now): no arm passed (a) 1: no stage B"; exit 0; fi
last=0
for one in ${B//;/ }; do  # one arm a reader run, so each arm's result is reported when it is read
  echo "stage1196 $(now): stage B: $one"
  read_arms "$one"; rc=$?; [ $rc = 0 ] || last=$rc
  table || { echo "stage1196 $(now): the table failed after stage B ($one)"; exit 14; }
  echo "stage1196 $(now): stage B reader rc $rc"; sed -n '/VERDICT PER ARM/,/^$/p' $O/ARMS.txt | cut -c1-600
  report "t1196-stageB-${one%%=*}" "task 1196 stage B (blocks 30 to 50 of ${one%%=*}, blx04 job 352) read on CPU, reader rc $rc: $O/ARMS.txt"
done
exit $last
