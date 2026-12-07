#!/bin/bash
# callK.sh (task 1451, 15:10 PST 12-07): the staging batch and smoke run of bh-glx-110-a09u20, queued with a wait:
# its build and device jobs are submitted by the run's remote driver once the pre-check run
# stage-check-a09u20-1207T224555 has written nodes/bh-glx-110-a09u20.fit and our jobs hold at most 3 nodes.
cd /home/smarton/fasth3/tt-metal || exit 1
X=tt-project/exabox/submit.sh; O=tt-project/t1451/tmp; D=/home/smarton/fasth3/data/t1422
$X tt-project/worktrees/t1451 tt-project/t1451/exa-smoke1451.sh --node bh-glx-110-a09u20 --time 30 --repeat 4 --share-build \
  --wait-node 300 --name stage-a09u20 --with tt-project/t1451/drive_t1451.py --with $D/cases.json \
  --with $D/frames/ex4-first.png --with $D/frames/ex4-last.png \
  --purpose "t1451 staging batch and smoke: ErosMax v1.0 low-step, hedgehog first+last 10 s, 2 clips matched against blx04 job 454" \
  > $O/stage-submitK.txt 2>&1
rc=$?; echo "submit rc=$rc"
run=$(sed -n 's/^run=//p' $O/stage-submitK.txt | tail -n 1); [ -z "$run" ] || echo $run > $O/stage.run
tail -c 1500 $O/stage-submitK.txt | cut -c1-300
