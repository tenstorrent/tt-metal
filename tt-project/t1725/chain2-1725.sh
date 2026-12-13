#!/bin/bash
# t1725, second chain on yyz2-d30u08 (12-13, coordinator update 00:05 PST): the rebased head against the ltx-rt tip
# with keep_audio_encoder at each tree's default: stage both trees, then chainbox1725.sh's three jobs (pair, device
# case, served-order pair) with out folders of their own (suffix def) and the results in box2. Nothing is pushed.
#   chain2-1725.sh <base commit 12 hex> <head commit 12 hex>
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; X=$P/worktrees/t1725/tt-project/t1725
export T1725_BASE=${1:?base} T1725_HEAD=${2:?head} T1725_L=/home/smarton/fasth3/data/t1725/box2 T1725_SFX=def
export KEEPTXT="keep_audio_encoder at each tree's default"
mkdir -p $T1725_L/jobs
if [ ! -e $T1725_L/STAGED ]; then
  bash $X/stage1725.sh $T1725_BASE $T1725_HEAD > $T1725_L/jobs/stage.log 2>&1 || { echo "stage: $(tail -n 2 $T1725_L/jobs/stage.log | tr '\n' ' ')" > $T1725_L/FAIL; exit 0; }
  cp /home/smarton/fasth3/data/t1725/box/t1709-cuta.jsonl /home/smarton/fasth3/data/t1725/box/QUADREPLY $T1725_L/ 2> /dev/null
  tail -n 4 $T1725_L/jobs/stage.log > $T1725_L/STAGED
fi
exec bash $X/chainbox1725.sh
