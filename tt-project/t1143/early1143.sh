#!/bin/bash
# early1143.sh <tag> <label> <clip name>... [-- <served clip name>...]: wait until a job has kept the named clips, export them with
# their difference videos and notify the paths with each clip's switches from its job record (spec: "send each result by ttp notify the
# minute it exists (clip paths first, readings after)"). The names after -- are index rows that go in the same text (the as-served clip).
# CPU only; started detached.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
D=$P/t1143
R=/home/smarton/fasth3/data/t1143
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
TAG=$1; LABEL=$2
shift 2
MINE=(); BESIDE=(); side=0
for n in "$@"; do
  if [ "$n" = "--" ]; then side=1; elif [ $side = 1 ]; then BESIDE+=("$n"); else MINE+=("$n"); fi
done
end=$(($(date +%s) + 36000))
while :; do
  ok=1
  for n in "${MINE[@]}"; do [ -e $R/out/$LABEL/$n.json ] || ok=0; done
  [ $ok = 1 ] && break
  [ "$(date +%s)" -ge $end ] && { echo "early1143 $TAG: the clips were not kept within 10 h; no notify sent"; exit 1; }
  sleep 5
done
echo "early1143 $TAG: clips kept at $(date -u +%H:%M:%S) UTC"
(cd $R/tmp && $P/harness/bin/fasth3-cpu $PY -I $D/post1143.py $LABEL) >> $D/early.$TAG.post.log 2>&1
echo "early1143 $TAG: export rc=$? at $(date -u +%H:%M:%S) UTC"
(cd $R/tmp && $PY -I $D/post1143.py --text "${MINE[@]}" "${BESIDE[@]}") > $D/early.$TAG.notify.txt || { echo "early1143 $TAG: no text"; exit 1; }
cat $D/early.$TAG.notify.txt
$P/harness/bin/ttp notify --severity normal "$(cat $D/early.$TAG.notify.txt)"
echo "early1143 $TAG: notify rc=$? at $(date -u +%H:%M:%S) UTC"
$P/harness/bin/ttp progress report result --key "early.$TAG" "clips of $LABEL exported and their paths notified: ${MINE[*]}" || true
