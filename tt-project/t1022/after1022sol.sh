#!/bin/bash
# t1022: what follows the sol chain (one blx04 job at the head whose default runs forward 4 sparse: arm P, no switch
# set, 8 seeds), as one detached job. It waits for the chain's rc file, so nothing here loads the host while the job
# times its decodes (#866). Nothing is judged here.
#   the chain's result lines, the job's own path proof (its last lines: the driver asserts for every clip 2 of 4
#   forwards at latent 32x56 and forward 4 alone sparse), how close arm P's clips are to arm S's clips of job 438 on
#   the same seeds (close1022.py), the timing table (fasth3_ab.py table) -> <out>/P.txt, then the marker <out>/P.ready
#   ttp detach after1022sol --idle-ok "waits on the blx04 broker" -- bash <this folder>/after1022sol.sh <the chain's rc file> <commit, 12 characters>
set -o pipefail
RC=${1:?the chain rc file}; SHA=${2:?commit}
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1022
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
O=$R/out/$SHA-sol; SO=$R/out/4dd5215c522c-first2
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M PST') $*"; }
until [ -e "$RC" ]; do sleep 30; done
say "the device chain ended rc=$(cat "$RC"): $(tail -2 "$D/chain1022sol.results" 2>/dev/null | tr '\n' ' ')"
[ -s "$O/results.jsonl" ] || { say "no clip on record in $O"; exit 3; }
{
  echo "== chain: $(cat "$D/chain1022sol.results" 2>/dev/null | tr '\n' ';')"
  echo "== the job's last lines (batch/run.log)"
  tail -4 "$O/batch/run.log" | cut -c1-300
  echo "== path lines of the clips (results.jsonl): arm kind seed | low-res line | Sol step and dense flag per forward | sparse per forward | wall s"
  $PY -I - "$O/results.jsonl" <<'PYEOF'
import json, sys
for l in open(sys.argv[1]):
    r = json.loads(l)
    print(r.get("arm"), r.get("kind"), r.get("seed"), "|", r.get("lowres_line"), "|", r.get("sol_steps"), "|", r.get("sparse"), "|", r.get("wall_s"))
PYEOF
  echo "== arm P against job 438's arm S clips of the same seeds"
  timeout 280 "$CPU" $PY -I "$D/close1022.py" "$O" "$SO" P S; echo "close rc=$?"
  echo "== timing (fasth3_ab.py table)"
  $PY "$D/fasth3_ab.py" table "$O/results.jsonl"; echo "table rc=$?"
} > "$O/P.txt" 2>&1
date > "$O/P.ready"
say "arm P: $(grep -E 'rc=|^P against' "$O/P.txt" | tr '\n' ' ' | cut -c1-400)"
