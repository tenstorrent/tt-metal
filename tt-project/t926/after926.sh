#!/bin/bash
# t926: runs after chain926 (the per-call A/B) and starts the clip A/B chain. It waits for chain926.done, reports
# each new block as a result, and, when all 15 blocks are in with the same op output in every arm, writes best.env
# (the exit slack of the fastest group arm, only when it beats the default slack 5 by more than 0.03 ms a call) and
# runs chainclip926.sh. Exit 4: the per-call chain did not finish clean or the outputs differ: no clip jobs.
# Launch: ttp detach after926 --idle-ok "waits on the blx04 broker" -- bash tt-project/t926/after926.sh
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); RES=/home/smarton/fasth3/data/t926/ab/results.jsonl
n0=0
while [ ! -e $D/chain926.done ]; do
  n=$(grep -c '^{"arm"' $RES 2>/dev/null); n=${n:-0}
  if [ "$n" -gt "$n0" ]; then ttp progress report result --key t926-ab-blocks "per-call A/B: $n of 15 blocks" >/dev/null 2>&1 || true; n0=$n; fi
  sleep 30
done
[ "$(cat $D/chain926.done)" = 0 ] || { echo "chain926 ended $(cat $D/chain926.done): no clip jobs"; exit 4; }
python3 $D/ab926_table.py $RES --json $D/ab926.json || exit 4
python3 - $D/ab926.json $D/best.env <<'PY' || exit 4
import json, sys
t = json.load(open(sys.argv[1])); a = t["arms"]
if not t["same_output"]:
    sys.exit("the arms' op outputs differ: no clip jobs")
med = {k: v["median_of_block_medians"] for k, v in a.items() if k.startswith("group")}
best = min(med, key=med.get)
if best != "group5" and med["group5"] - med[best] > 0.03:
    open(sys.argv[2], "w").write(f"TT_T926_STATIC_SLACK={best[5:]}\n")
    print(f"best.env: slack {best[5:]} ({med[best]:.3f} ms against {med['group5']:.3f} at slack 5)")
else:
    print(f"no best.env: slack 5 stays ({med['group5']:.3f} ms; best {best} {med[best]:.3f})")
PY
exec bash $D/chainclip926.sh
