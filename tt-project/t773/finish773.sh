#!/bin/bash
# t773 closing step after the stop rule (no device, no job submitted): wait for the already running dump job to end,
# compute the attention mass of the Q/K dumps on the CPU, write the share report and the overlap tables, then drop the
# Q/K dumps (masks and mass files stay). Output: /home/smarton/fasth3/data/t773/post773.report.txt.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t773
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python3
JOB=${1:?broker job id of the running dump job}
for _ in $(seq 40); do
  tt-device-mcp status -j "$JOB" 2>&1 | grep -qiE 'running|queued' || break
  sleep 20
done
tt-device-mcp status -j "$JOB" 2>&1 | grep -iE 'status|exit' | head -4
cd "$R" || exit 2
have() { local u o=; for u in "$@"; do [ -e dump/$u/meta.json ] && o="$o dump/$u"; done; echo $o; }
for u in time-158 dump-158-city dump-158-kitchen; do
  ls dump/$u/q_s*_l*.npy >/dev/null 2>&1 && $PY "$D/overlap.py" mass "dump/$u" --rm-k 2>&1 | grep -v "ttnn:\|Config{" &
done
wait
{
  echo "== share report"; $PY "$D/report.py"
  echo "== overlap, 6 s"; $PY "$D/overlap.py" table $(have time-158 dump-158-city dump-158-kitchen)
  echo "== overlap, 10 s"; $PY "$D/overlap.py" table $(have time-243)
  echo "== chain results"; cat "$D/chain773.results"
} 2>&1 | grep -v "ttnn:\|Config{" > post773.report.txt.tmp
rc=${PIPESTATUS[0]}
mv post773.report.txt.tmp post773.report.txt
for u in time-158 dump-158-city dump-158-kitchen; do
  for f in dump/$u/q_s*_l*.npy; do
    m=${f/\/q_s//mass_s}; [ -e "$m" ] && rm -f "$f" "${f/\/q_s//k_s}"
  done
done
timeout 60 du -sh dump/* 2>/dev/null
exit $rc
