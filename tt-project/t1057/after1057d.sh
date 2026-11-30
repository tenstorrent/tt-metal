#!/bin/bash
# t1057: the CPU measures of the all-dense Mystic set (job label mysticd), after chain1057d: post1057.py with
# T1057_SET=dense, one process at a time through fasth3-cpu, then VBench through fasth3-score, then the page (both sets).
#   launched with: ttp detach post1057d --idle-ok "waits on the blx04 broker chain, then on exabox Slurm scoring" -- after1057d.sh
# A stage that fails is named and the next ones still run; post1057.py skips what is on disk, so a rerun resumes.
D=$(cd "$(dirname "$0")" && pwd); H=$D/../harness/bin
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
export T1057_SET=dense
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
n=0; while [ ! -e "$D/chain1057d.done" ] && [ $n -lt 240 ]; do n=$((n + 1)); sleep 60; done
[ -e "$D/chain1057d.done" ] || { echo "after1057d: the chain did not end within 4 h $(now)"; exit 3; }
echo "after1057d: chain ended with code $(cat "$D/chain1057d.done") $(now)"; rc=0
for stage in numbers bg pairs stills page; do
  echo "== $stage $(now)"
  "$H/fasth3-cpu" $PY -I "$D/post1057.py" $stage || { echo "after1057d: stage $stage failed $(now)"; rc=1; }
done
"$H/ttp" obligation progress o278 "task 1057: all-dense Mystic set measured (shimmer, background, pairs, stills) $(now); VBench next" || true
L=/home/smarton/fasth3/data/t1057/vbench-dense.list
if [ -s $L ]; then
  echo "== vbench $(now)"
  "$H/fasth3-score" --list $L || { echo "after1057d: scoring failed $(now)"; rc=1; }
  "$H/fasth3-cpu" $PY -I "$D/post1057.py" page || rc=1
fi
echo "after1057d: done rc=$rc $(now)"; exit $rc
