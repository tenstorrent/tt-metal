#!/bin/bash
# t744: after the push. Checks ltx-rt holds the 8-thread cap and the LoFi default, records the LoFi commit as #731's
# landed sha, removes the landing e2e's staging on blx06 (ledger #5662's own undo) and closes that entry.
# Safe to run twice. Exit 1: not landed. 75: GitHub ssh fails or blx06 is busy.
set -o pipefail
P=/home/smarton/fasth3/tt-metal; WT=$P/tt-project/worktrees/t731
CAP=e48117469c20381eff02ac317f46879151989acc; LOFI=d1bee3351828d3241ab39cc72d5be6368ec03a96
cd $WT || exit 2
timeout 120 git fetch origin ltx-rt 2>&1 | tail -2 || { echo "fetch failed: GitHub ssh"; exit 75; }
tip=$(git rev-parse FETCH_HEAD)
git merge-base --is-ancestor $CAP $tip && git merge-base --is-ancestor $LOFI $tip || { echo "not landed: ltx-rt is $tip"; exit 1; }
echo "landed: ltx-rt $tip contains $CAP and $LOFI"
ttp task FastH3 superseded 731 $LOFI || echo "superseded rc $? (already recorded?)"
ttp lock blx06 -- ssh -o BatchMode=yes -o ConnectTimeout=20 g14blx06 rm -rf $P/tt-project/worktrees/t731e $P/tt-project/t731e \
  /home/smarton/fasth3/data/t731e || { rc=$?; echo "blx06 staging not removed (rc $rc)"; exit 75; }
ttp machines change close 5662 || echo "ledger close rc $? (already closed?)"
echo "blx06 staging removed, ledger #5662 closed"
