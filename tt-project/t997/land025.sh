#!/bin/bash
# t997: land the Mystic 0.25 hash add on ltx-rt once its hash is confirmed on the whole file (user msg #1613 and the
# coordinator update of 22:03 PST 11-28: this add is not held for rows). Runs as the on_pass_cmd once sulphur's copy
# of /home/sulphur/models/v1/v1tm025.safetensors is whole, or by hand; safe to run twice (a recorded push is not
# started again). The prepared commit passed its host tests, `ttp checks --target origin/ltx-rt` and the lean-code
# lane in run 3601. `ttp push` rebases it if ltx-rt moved and runs the checks again.
# Exit 0: the push started (its marker is in push025.marker), is recorded, or ltx-rt already has the commit.
# 1: the copy still runs. 2: the worktree is not at the head. 3: the file's hash is not the commit's: nothing lands,
# ask sulphur (land025.mismatch has both). 5: ttp push refused or printed no marker. 6: no hash read. 75: fetch failed.
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t997; WT=$P/tt-project/worktrees/t997; TTP=$P/tt-project/harness/bin/ttp
HEAD_SHA=c70e2d5810b4b0c6f296010a7827b1ba4a0c7a93
DG=/home/smarton/fasth3/data/t979/k/post/v1tm025.digest
out=$(bash $D/digest025.sh 2>&1); rc=$?
[ $rc = 0 ] || { echo "land025: $out"; [ $rc = 1 ] && exit 1; exit 6; }
got=$(awk '{print $1}' $DG)
want=$(git -C $WT show $HEAD_SHA:models/tt_dit/pipelines/minimax_h3/policy.py | sed -n 's/^EROS_MAX_V1_TURBO_MYSTIC_025 = "\([0-9a-f]\{64\}\)"$/\1/p')
[ ${#want} = 64 ] || { echo "land025: no constant read from $HEAD_SHA"; exit 6; }
if [ "$got" != "$want" ]; then
  printf 'file %s\ncommit %s\n' "$got" "$want" > $D/land025.mismatch
  echo "land025: MISMATCH: the whole file's header hash is $got, the commit has $want: nothing lands, ask sulphur"; exit 3
fi
echo "land025: hash confirmed on the whole file: $(cat $DG)"
cd $WT || exit 2
[ "$(git rev-parse HEAD)" = $HEAD_SHA ] || { echo "land025: worktree head is $(git rev-parse HEAD), not $HEAD_SHA"; exit 2; }
if [ -s $D/push025.marker ]; then
  $TTP push --result "$(cat $D/push025.marker)" --pushed; rc=$?
  [ $rc = 0 ] || [ $rc = 1 ] && { echo "land025: a push of this head is already recorded ($(cat $D/push025.marker), probe rc $rc)"; exit 0; }
  echo "land025: the recorded push ended without landing (probe rc $rc): starting another"
fi
timeout 120 git fetch -q origin ltx-rt || { echo "land025: fetch failed"; exit 75; }
tip=$(git rev-parse FETCH_HEAD)
git merge-base --is-ancestor $HEAD_SHA $tip && { echo "land025: already on ltx-rt: $tip contains $HEAD_SHA"; exit 0; }
out=$($TTP push --detach 2>&1); rc=$?
echo "$out" | tail -8
m=$(echo "$out" | sed -n 's/^marker: //p' | tail -1)
[ $rc = 0 ] && [ -n "$m" ] || { echo "land025: ttp push --detach rc $rc, no marker"; exit 5; }
echo "$m" > $D/push025.marker.new && mv $D/push025.marker.new $D/push025.marker
echo "land025: push started $(TZ=America/Los_Angeles date '+%H:%M PST'), marker $m"
