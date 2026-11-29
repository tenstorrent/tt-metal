#!/bin/bash
# t997: the model-free re-run of the Mystic rows on a 0.25 file, started once its converted weights are on blx04
# (user msg 1613 (2); coordinator update 23:11 PST 11-28). blx04's broker only, 600 s preemptable jobs, one chain a
# file at a time (a lock; the broker's FastH3 admission orders the jobs of the two files), scoring on blx04's 4 places.
#   rerun025.sh m <commit>   Mystic Turbo rows on v1tm025: prep025.sh, then chain997.sh m (8 labels)
#   rerun025.sh f <commit>   Mystic Full 6 s text step-cache row on v1nm025, camera prompts: t940's setup940.sh and
#                            chain940cam.sh (clips, background rows, sheet, VBench, summary.txt)
# Launch: ttp detach rerun025<m|f> --idle-ok "waits on the 0.25 file's converted weights, then the blx04 broker" \
#           -- bash tt-project/t997/rerun025.sh <m|f> <commit>
# Exit: the chain's end marker (0: every job ended 0). 3: set-up failed. 4: leaf025.sh's 4 (a model run looks at the
# conversion). 5: no file or converted weights after 10 h. 6: a live stream or the disk check held the box for 4 h.
# 7: the file's header hash is not in policy.py at <commit> (its defaults would not apply): nothing is run.
set -uo pipefail
K=${1:?m or f}; SHA=${2:?commit}
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t997; H=$P/harness/bin; T0=$(date +%s)
case $K in m) STEM=v1tm025 ;; f) STEM=v1nm025 ;; *) echo "m or f"; exit 2 ;; esac
say() { echo "[$(TZ=America/Los_Angeles date '+%m-%d %H:%M %Z')] $*"; }
while :; do
  L=$(bash $D/leaf025.sh $STEM 2>&1); rc=$?
  [ $rc = 0 ] && break
  [ $rc = 1 ] || { say "stopped, leaf025.sh rc $rc: $L"; exit $rc; }
  [ $(($(date +%s) - T0)) -lt 36000 ] || { say "after 10 h: $L"; exit 5; }
  sleep 120
done
say "converted weights of $STEM: $L"
F=$(bash $D/where025.sh $STEM 2>&1) || { say "no whole file of $STEM: $F"; exit 3; }
dg=$(T997_025_FILE=$F T997_025_OUT=/home/smarton/fasth3/data/t979/k/post/$STEM.digest \
  bash $D/digest025.sh 2>&1) || { say "no header hash of $STEM: $dg"; exit 3; }
h=${dg%% *}; [ ${#h} = 64 ] || { say "no header hash of $STEM: $dg"; exit 3; }; say "header hash $h"
ttp progress report result --key t997-rerun025$K-ready "$STEM is whole on blx04 with converted weights at $L, header hash $h" || true
# read whole, then search: `git show | grep -q` under pipefail fails when grep ends on its match before git's last write
pol=$(git -C $P/.. show $SHA:models/tt_dit/pipelines/minimax_h3/policy.py) || { say "policy.py at $SHA cannot be read"; exit 3; }
grep -qF "\"$h\"" <<< "$pol" || {
  say "header hash $h is not in policy.py at $SHA"
  ttp note "t997: the header hash of $STEM.safetensors on blx04 ($h) is not in policy.py at ${SHA:0:12}: its defaults would not apply, the re-run is not started" || true
  exit 7; }
if [ $K = m ]; then
  out=$($H/fasth3-cpu bash $D/prep025.sh $SHA $STEM 2>&1) || { say "prep025.sh failed: $out"; exit 3; }
  say "$out"
  ttp note "t997: $STEM converted weights for the re-run are links, no second copy: ${out#prep025: ready: }" || true
else
  out=$(T940_STEM=$STEM T940_LEAF=$L $H/fasth3-cpu bash $P/t940/setup940.sh $SHA 2>&1) || { say "setup940.sh failed: $out"; exit 3; }
  say "$out"
fi
exec 9> /home/smarton/fasth3/data/t979/rerun025$K.lock; flock 9
n=0; until ttp occupancy blx04 --step test > /dev/null 2>&1 && $H/fasth3-blx04-disk > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "a live stream or the disk check held blx04 for 4 h: nothing submitted"; exit 6; }
  sleep 60
done
if [ $K = m ]; then
  T997_RESUME7=1 bash $D/chain997.sh m $SHA m10a m6a mk10a mk6 m10b m10c m6b mk10b 9>&-
  rc=$(cat $D/chain997m.done 2> /dev/null || echo 9)
else
  T940_STEM=$STEM T940_CAMC=$SHA T940_TASK=t997 T940_SCORE_LOCAL=1 FH_URGENT_TASK=t997 bash $P/t940/chain940cam.sh 9>&-
  rc=$(cat $P/t940/chain940cam-$STEM.done 2> /dev/null || echo 9)
fi
ttp progress report result --key t997-rerun025$K-chain "the $STEM re-run chain ended, rc $rc" || true
say "chain ended, rc $rc"; exit $rc
