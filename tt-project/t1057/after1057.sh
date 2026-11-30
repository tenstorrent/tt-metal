#!/bin/bash
# t1057: the CPU measures after the chain (post1057.py), one process at a time through fasth3-cpu, then VBench
# through fasth3-score. No clip is timed beside them: it starts only once chain1057.done exists.
#   launched with: ttp detach post1057 --idle-ok "waits on the blx04 broker chain, then on exabox Slurm scoring" -- after1057.sh
# A stage that fails is named and the next ones still run; post1057.py skips what is on disk, so a rerun resumes.
D=$(cd "$(dirname "$0")" && pwd); H=$D/../harness/bin
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
n=0; while [ ! -e "$D/chain1057.done" ] && [ $n -lt 240 ]; do n=$((n + 1)); sleep 60; done
[ -e "$D/chain1057.done" ] || { echo "after1057: the chain did not end within 4 h $(now)"; exit 3; }
echo "after1057: chain ended with code $(cat "$D/chain1057.done") $(now)"; rc=0
for stage in joba numbers bg pairs stills page; do
  echo "== $stage $(now)"
  "$H/fasth3-cpu" $PY -I "$D/post1057.py" $stage || { echo "after1057: stage $stage failed $(now)"; rc=1; }
done
L=/home/smarton/fasth3/data/t1057/vbench.list
if [ -s $L ]; then
  echo "== vbench $(now)"
  "$H/fasth3-score" --list $L || { echo "after1057: scoring failed $(now)"; rc=1; }
  "$H/fasth3-cpu" $PY -I "$D/post1057.py" page || rc=1
fi
echo "after1057: done rc=$rc $(now)"; exit $rc
