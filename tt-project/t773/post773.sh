#!/bin/bash
# t773 follow-on to chain773.sh, no model in the loop: wait for the chain, compute the attention mass of the Q/K dumps
# (CPU), run the det-158 job (dense, sol and hostdelay gens of one prompt and seed), then the overlap tables and the
# share report. Output: /home/smarton/fasth3/data/t773/post773.report.txt.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t773
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python3
CHAIN_RC=${CHAIN_RC:?rc file of the detached chain773}
while [ ! -e "$D/chain773.done" ] && [ ! -s "$CHAIN_RC" ]; do sleep 30; done
[ -e "$D/chain773.safety_stop" ] && { echo "safety stop: no further job"; cat "$D/chain773.safety_stop"; exit 3; }
cd "$R" || exit 2
mass() { for u in "$@"; do ls dump/$u/q_s*_l*.npy >/dev/null 2>&1 && $PY "$D/overlap.py" mass "dump/$u" --rm-k 2>&1 | grep -v "ttnn:\|Config{"; done; }
mass time-158 dump-158-city dump-158-kitchen dump-158-fox1 dump-243-city
CHAIN_MODES=det-158 bash "$D/chain773.sh"
have() { local u o=; for u in "$@"; do [ -e dump/$u/meta.json ] && o="$o dump/$u"; done; echo $o; }
{
  echo "== share report"; $PY "$D/report.py"
  echo "== overlap, 6 s"; $PY "$D/overlap.py" table $(have time-158 det-158 dump-158-city dump-158-kitchen dump-158-fox1)
  echo "== overlap, 10 s"; $PY "$D/overlap.py" table $(have time-243 dump-243-city)
  echo "== same prompt and seed, two runs (time-158, det-158)"
  [ -e dump/det-158/meta.json ] && $PY "$D/overlap.py" same dump/time-158 dump/det-158
  echo "== chain results"; cat "$D/chain773.results"
} 2>&1 | grep -v "ttnn:\|Config{" > post773.report.txt.tmp
mv post773.report.txt.tmp post773.report.txt
