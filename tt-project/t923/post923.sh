#!/bin/bash
# t923 post-processing behind the device chain, CPU only (launched with ttp detach; from t916's post916.sh):
#   1. once the hifi arm (dense and Sol, text and image jobs) is done: VBench of its 20 clips through fasth3-score.
#      It goes to the exabox CPUs when the route is up and /data there has 200,000 free inodes or more, so it adds no
#      load on blx04 while the lofi job is timed; else it waits for the chain's end and runs on blx04's 4 places;
#   2. once chain923 has ended: sheet923.py measure (first pass, sound after sulphur's served export, frames, crops),
#      the timing table and its reconcile, vb923.py sum, the page.
# This script starts, stops and times no scoring process itself. A rerun resumes: sheet.json and the VBench logs keep
# what is done. Log: the detach log of this job.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t923
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; PUB=/home/smarton/fasth3/private/fasth3-preview-sol-sheet
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
fail=0; scored=0
inodes() {  # free inodes of exabox /data over the one shared connection; empty when the route is down
  $P/harness/bin/fasth3-exabox-conn ssh 'df -i /data | tail -1' 2>/dev/null | awk '{print $4}' | grep -E '^[0-9]+$' | head -1
}
score() {  # <exabox|local>
  $PY -I $D/vb923.py list || { fail=1; return; }
  local n; n=$(wc -l < $R/vb/list.txt)
  [ "$n" -gt 0 ] || { echo "[post923] no clips to score"; fail=1; return; }
  echo "[post923] scoring $n clips ($1) $(now)"
  if [ $1 = exabox ]; then $P/harness/bin/fasth3-score --list $R/vb/list.txt
  else $P/harness/bin/fasth3-score --local --list $R/vb/list.txt; fi || { echo "[post923] fasth3-score rc=$?"; fail=1; }
  $PY -I $D/vb923.py sum > $R/vb/sum.log 2>&1 || { echo "[post923] vb923 sum failed"; tail -5 $R/vb/sum.log; fail=1; }
  scored=1
  ttp progress report result --key t923-vbench "VBench of dense and Sol clips $(now): $(tail -1 $R/vb/vbench.txt 2>/dev/null)" || true
}
seen() {  # one progress report per arm, when its done marker first shows (the chain itself reports only at its end)
  local arm; for arm in fill hifi lofi; do
    eval "[ -z \"\$seen_$arm\" ]" && [ -e $R/out/$arm/done ] || continue
    eval "seen_$arm=1"; echo "[post923] $arm done $(now)"
    ttp progress report result --key t923-$arm-seen "$arm job done $(now): $({ wc -l < $R/out/$arm/results.jsonl; } 2>/dev/null || echo 0) clips recorded" || true
  done
}
n=0; until [ -e $R/out/hifi/done ] || [ -e $D/chain923.done ]; do
  n=$((n + 1)); [ $n -le 720 ] || { echo "[post923] neither the hifi arm nor chain923 done after 12 h"; exit 4; }; seen; sleep 60; done
seen
if [ -e $R/out/hifi/done ] && [ ! -e $D/chain923.done ]; then
  free=$(inodes)
  echo "[post923] hifi arm done $(now); exabox /data free inodes: ${free:-route down}"
  if [ -n "$free" ] && [ "$free" -ge 200000 ] && [ ! -e $P/state/fasth3-score/exabox-off ]; then score exabox; fi
fi
n=0; until [ -e $D/chain923.done ]; do
  n=$((n + 1)); [ $n -le 720 ] || { echo "[post923] chain923 not done after 12 h"; exit 4; }; seen; sleep 60; done
seen
echo "[post923] chain923 ended ($(cat $D/chain923.done)) $(now)"; cat $D/chain923.results 2>/dev/null
ls $R/out/hifi/dense/*.mp4 $R/out/hifi/sol/*.mp4 > /dev/null 2>&1 || { echo "[post923] no clips of both arms"; exit 5; }
mkdir -p $R/sheet
# the split table and its reconcile (per-forward x forwards + stages = whole clip), text and image jobs
{
  for t in t2v i2v; do
    echo "reconcile, $t job, dense -> Sol (changed parts: forwards, set-up):"
    $PY -I $D/fasth3_ab.py table $R/out/hifi/results.jsonl --reconcile 243.$t.dense 243.$t.sol forwards,set-up 2>&1 \
      | $P/harness/bin/fasth3-reconcile 2>&1; echo "  rc ${PIPESTATUS[1]} (0: the changed parts explain the clip change within 0.1 s)"
  done
} > $R/sheet/reconcile.txt 2>&1 || true
cat $R/sheet/reconcile.txt
sheet() { $P/harness/bin/fasth3-cpu $PY -I $D/sheet923.py "$@" || { echo "[post923] sheet923 $* failed rc=$?"; fail=1; }; }
sheet measure
ttp progress report result --key t923-sheet "first pass, sound after export and sheet written $(now): $PUB/index.html" || true
if [ $scored = 0 ]; then
  free=$(inodes)
  if [ -n "$free" ] && [ "$free" -ge 200000 ]; then score exabox; else score local; fi
  sheet page
fi
cat $R/vb/vbench.txt 2>/dev/null
echo "[post923] done fail=$fail $(now)"
exit $fail
