#!/bin/bash
# post1196.sh: what follows task 1196's device job without a model: waits for the arms chain (arms.done), checks the
# rows (rows1196.py), reads each arm's rows on CPU (cpurun1196.sh; waits while host memory is short) and writes
# ARMS.txt (read1196.py). Arm 0 is read for blocks 1 and 37 only (the extra rows) when its rows equal job 274's bit for
# bit: task 1190's figures on those rows then stand for the rest; else for the judged blocks as the other arms.
# Launch: ttp detach --idle-ok "waits on the blx04 broker, then on host memory" --cores 4 --mem-gb 140 --results GLOB post -- bash post1196.sh
set -uo pipefail
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1196; W=/home/smarton/fasth3/data/t1196
O=/home/smarton/fasth3/private/lightx2v-text-fwd1/attention-arms; PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
n=0; until [ -s $D/arms.done ]; do
  n=$((n + 1)); [ $n -le 600 ] || { echo "post1196 $(now): the arms chain has not ended after 10 h"; exit 11; }
  sleep 60; done
echo "post1196 $(now): the arms chain ended (rc $(cat $D/arms.done))"; cat $D/arms.results
if ! ls $W/out/lx.d/lx.d-c4-s42-arm*.fwd.pt > /dev/null 2>&1; then
  echo "post1196 $(now): no arm kept its rows: nothing to read"; python3 -I $D/read1196.py --out $O/ARMS.txt > /dev/null; exit 12
fi
$T/harness/bin/fasth3-cpu $PY -I $D/rows1196.py || { echo "post1196 $(now): the rows check failed"; exit 13; }
SPEC=$(python3 -I - <<'PYEOF'
import json
from pathlib import Path
W = Path("/home/smarton/fasth3/data/t1196")
rows = json.loads((W / "cpu-left/rows.json").read_text())
same = rows.get("same_as_274") or {}
equal = same.get("files", 0) > 0 and not same.get("differ")
spec = []
for arm in ("arm0", "arm1", "arm2", "arm3"):
    d = W / f"out/lx.d/lx.d-c4-s42-{arm}.blocks"
    if (d / "in.all.pt").exists() and arm in rows["arms_with_rows"]:
        spec.append(f"{arm}={d}:{'0,36' if arm == 'arm0' and equal else '0,29-49'}")
print(";".join(spec))
PYEOF
)
[ -n "$SPEC" ] || { echo "post1196 $(now): no arm with rows to read"; exit 12; }
echo "post1196 $(now): reading $SPEC"
n=0; while :; do
  rc=0; bash $D/cpurun1196.sh "$SPEC" || rc=$?
  [ $rc = 75 ] || break
  n=$((n + 1)); [ $n -le 180 ] || { echo "post1196 $(now): host memory short for 6 h"; break; }
  sleep 120
done
python3 -I $D/read1196.py --out $O/ARMS.txt > /dev/null || { echo "post1196 $(now): the table failed"; exit 14; }
echo "post1196 $(now): reader rc $rc; $O/ARMS.txt written"
sed -n '/VERDICT PER ARM/,/^$/p' $O/ARMS.txt | cut -c1-600
exit $rc
