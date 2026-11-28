#!/bin/bash
# bgland979.sh <sha12>: the CPU steps after the landing job (chain979b), safe to rerun.
# 1) proof table land-proof-<sha12>.txt: arm, switch and sparse forwards of every clip in out-land-<sha12> (a landed cell
#    reads 1 sparse forward at 4 steps with no switch set, every other cell 0);
# 2) background rows of the 4 s pair the job exported, dense against the landing head with no switch:
#    bg/mystic-r2v-4s-4.land.jsonl, pictures in the sheet folder's bg/mystic-r2v-4s-4-land/;
# 3) the sheet rebuilt.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data/t979; S=/home/smarton/fasth3/private/sol-mystic-ref-sheet
O=$D/out-land-${1:?sha12}; PY=$R/python_env/bin/python; c=mystic-r2v-4s-4
[ -d "$O" ] || { echo "no $O: the landing job wrote nothing"; exit 1; }
$PY - "$O" > "$D/land-proof-$1.txt" <<'PY'
import json, sys
from pathlib import Path
for log in sorted(Path(sys.argv[1]).glob("*/results.jsonl")):
    for line in log.read_text().splitlines():
        r = json.loads(line)
        print(r["cell"], r["arm"], f"s{r['seed']}", r["kind"], "env", json.dumps(r["env"]), "sparse_forwards", r["sparse_forwards"],
              "flags", r["sol_flags"], "wall_s", round(r["wall_s"], 2), "job", r["job"])
for proof in sorted(Path(sys.argv[1]).glob("trace_proof_*.json")):
    print(proof.name, proof.read_text().strip())
PY
cat "$D/land-proof-$1.txt"
rc=0
if ls "$O/$c"/dense_s*.mp4 > /dev/null 2>&1 && [ ! -s "$D/bg/$c.land.done" ]; then
  mkdir -p "$S/bg/$c-land"
  if "$R/tt-project/harness/bin/fasth3-cpu" "$PY" "$R/tt-project/t990/bgstab.py" "$O/$c" "$O/$c" --dense-glob 'dense_s*.mp4' \
      --arm-glob 'default_s*.mp4' --cell "$c" --out "$D/bg/$c.land.jsonl" --viz "$S/bg/$c-land" > "$D/bg/$c.land.log" 2>&1; then
    wc -l < "$D/bg/$c.land.jsonl" > "$D/bg/$c.land.done"
  else
    rc=1; echo "bgstab failed: $(tail -1 "$D/bg/$c.land.log")"
  fi
fi
[ -s "$D/bg/$c.land.jsonl" ] && $PY "$D/bg/rows.py" "$c.land"
TZ=America/Los_Angeles nice -n 19 $PY "$R/tt-project/t979/sheet979.py" || rc=1
echo "bgland979 finished rc=$rc"
exit $rc
