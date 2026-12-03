#!/bin/bash
# stage2-1187.sh: the matmul-fidelity arms of task #1187 as one detached job, no model run in between.
#   1. chain c1187bh: arm bh (the four off, QKV, feed-forward and attention matmuls at HiFi4 as arm d has them)
#      on seeds 44 and 42, one job (a second only for what the first did not keep)
#   2. measure; arm bh's cut on seed 44 is read from measure/s44.json
#   3. only if that cut is within 3 frames of arm d's (RULE.txt line 1): chains c1187bq, c1187bf, c1187bx, one
#      fidelity at HiFi4 each, seed 44, one job each, one after another; then measure again
#   4. score over the chains that ran
# The task's cap of 8 blx04 jobs is chain1187.sh's (it counts every *.ran here).
# Launch: ttp detach stage2-1187 --idle-ok "waits on the blx04 broker" -- bash stage2-1187.sh
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); O=/home/smarton/fasth3/private/sulphur3/full-default
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
now() { TZ=America/Los_Angeles date '+%H:%M PST %m-%d'; }
mkdir -p /home/smarton/fasth3/data/t1187/tmp && cd /home/smarton/fasth3/data/t1187/tmp || exit 3
bash $D/chain1187.sh c1187bh s3.bh ex4s-10-f49-bh-s44,ex4s-10-f49-bh-s42 - 2 || echo "STAGE2 chain c1187bh rc $? $(now)"
bash $D/after1187.sh measure c1187bh || echo "STAGE2 measure rc $? $(now)"
NEAR=$($PY -I -c 'import json, sys
a = json.load(open(sys.argv[1]))["arms"]; b, d = a.get("bh"), a.get("d")
print(int(bool(b and d and b["cut"] is not None and d["cut"] is not None and abs(b["cut"] - d["cut"]) <= 3)))' $O/measure/s44.json)
echo "STAGE2 arm bh cut within 3 frames of arm d on seed 44: ${NEAR:-unread} $(now)"
CH="c1187bh"
if [ "$NEAR" = 1 ]; then
  for x in bq bf bx; do
    bash $D/chain1187.sh c1187$x s3.$x ex4s-10-f49-$x-s44 - 1 || echo "STAGE2 chain c1187$x rc $? $(now)"
    CH="$CH c1187$x"
  done
  bash $D/after1187.sh measure $CH || echo "STAGE2 measure rc $? $(now)"
fi
bash $D/after1187.sh score $CH || echo "STAGE2 score rc $? $(now)"
echo "STAGE2 done: $CH $(now)"
