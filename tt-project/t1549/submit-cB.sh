#!/bin/bash
# Task 1549: submit chain cB (job B, the last of the task's two blx04 jobs) once the blx04 pause is lifted.
# Mechanical: run it from a worker run (ttp detach needs the run folder). Exit 0: the chain is started (or was);
# 75: blx04 is not ready; any other: a check failed and the line says which (that wake needs standard tier).
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/worktrees/t1549/tt-project/t1549; L=$P/worktrees/t1549-land
PLAN=$(cat $D/plan-cB.txt)
[ ! -e $D/cB.submitted ] || { echo "chain cB was already started: $(cat $D/cB.submitted)"; exit 0; }
timeout 50 $P/harness/bin/fasth3-box-health blx04 >/dev/null 2>&1 || { echo "blx04 is not ready (pause or broker)"; exit 75; }
git -C $L fetch -q origin ltx-rt || { echo "fetch of ltx-rt failed"; exit 4; }
[ "$(git -C $L rev-parse origin/ltx-rt)" = "$(git -C $L rev-parse HEAD^)" ] || { echo "ltx-rt moved past the land head's base: rebase the land head, make its tree copy, set SHA in run1549b.sh and chain1549b.sh, then job B"; exit 5; }
bash $D/run1549b.sh B check "$PLAN" - || { echo "the job script's input check failed"; exit 6; }
$P/harness/templates/device-lint.sh g15blx04 --env $P/t636/env636.yaml --timeout 600 t1549 bash $D/run1549b.sh B 570 "$PLAN" -; rc=$?
[ $rc != 75 ] || { echo "device-lint: a hold is set on blx04"; exit 75; }
[ $rc = 0 ] || { echo "device-lint refused the job (rc $rc)"; exit 7; }
cd $P/worktrees/t1549 || exit 8
$P/harness/bin/ttp detach chain1549b --idle-ok "waits on the blx04 broker" -- bash $D/chain1549b.sh cB B "$PLAN" - 1 || { echo "ttp detach failed"; exit 9; }
date -u +%FT%TZ > $D/cB.submitted
echo "chain cB started; done marker $D/cB.done, results $D/cB.results"
