#!/bin/bash
# t1072: the quality stages, model-free, after the chain's last job (no CPU batch beside a timed clip):
#   after1072.sh [chain name]
# waits for the chain's end marker, then: lossless export, the lists, VBench through fasth3-score (its own places,
# started beside the measures), the measures of RULE.txt, background stability, pairs, sheets, the per-arm montages,
# the table and a `result:` note with one line an arm. Every stage is resumable (a rerun skips what is on disk).
# The look (rule parts 8 and 9) is not in here: the table says OPEN for an arm until look.json names it.
#   launched with: ttp detach --idle-ok "waits on the blx04 chain, then on scoring" --step none after1072 -- bash .../after1072.sh
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1072
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; N=${1:-chain1072}
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
n=0; until [ -e $D/$N.done ]; do
  n=$((n + 1)); [ $n -le 720 ] || { echo "chain $N not ended after 6 h: nothing scored $(now)"; exit 3; }
  sleep 30; done
echo "chain $N ended with $(cat $D/$N.done) $(now): $(tail -1 $D/$N.results)"
mkdir -p $R/tmp; exec 9> $R/tmp/after1072.lock; flock 9   # one pass at a time
echo "pass starts $(now)"
FAIL=0
stage() {
  local rc=0
  echo "== $* start $(now)"
  $P/harness/bin/fasth3-cpu $PY -I $D/score1072.py "$@" || rc=$?
  echo "== $* rc=$rc $(now)"
  [ $rc = 0 ] || FAIL=1
  ttp progress report $([ $rc = 0 ] && echo result || echo failure) --key t1072-score-$1 "t1072 quality stage $1 ended rc=$rc $(now)" > /dev/null 2>&1 || true
}
stage export
stage lists
VB=
if [ -s $R/vbench.list ]; then
  $P/harness/bin/fasth3-score --list $R/vbench.list > $R/vbench.out 2>&1 &
  VB=$!
fi
stage measure
stage bg
stage pairs
stage sheets
stage looks
stage judge   # what is measured so far: the stills are ready for the look while VBench still runs
if [ -n "$VB" ]; then rc=0; wait $VB || rc=$?; echo "== vbench list rc=$rc $(now): $(tail -1 $R/vbench.out | cut -c1-200)"; [ $rc = 0 ] || FAIL=1; fi
stage judge
T=$($PY -I $D/score1072.py brief 2>&1 | cut -c1-6000)
ttp note "result: t1072 low-res first forwards on start + last-frame clips, quality numbers by RULE.txt, written $(now) (the look, rule parts 8 and 9, is still open: every arm says OPEN or MISS until it is done). Table: /home/smarton/fasth3/private/streaming/lowres-frames/TABLE.txt, pairs and sheets beside it. $T" || true
exit $FAIL
