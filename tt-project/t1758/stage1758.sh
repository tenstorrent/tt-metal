#!/bin/bash
# task 1758, project-host side: stage the scorer of pull request 68772 on yyz2-c21u08 as task 1711 staged it on its box:
# his models tree from commit c75cccda0748, task 1711's site folder and weights (sha256 list made here, checked there),
# the pull-request head's build (plan + two archives of task 1711 against the lane's build-f1d42f712847), our drivers
# and the four clips. Copies go through `ttp copy`; the assembly on the box is CPU work under `ttp lock --cpu`.
# Safe to run again: rsync resumes, the assembly is skipped once DONE-build is there. Exit 0 = staged and checked.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
D1=/home/smarton/fasth3/data/t1711; O=/home/smarton/fasth3/data/scorer-wide; K=tt-project/t1758
M=/mnt/raid/smarton/fasth3-c21u08/t1758; BOX=yyz2-c21u08
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp; [ -x $TTP ] || TTP=ttp
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
rs() { $TTP copy -- rsync -aH --partial --timeout=120 --bwlimit=50000 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" "$@"; }
mkdir -p $O/stage || exit 2
if [ ! -s $O/stage/weights.sha256 ]; then
  (cd $D1 && find vbcache -xdev -type f \( -name '*.pt' -o -name '*.pth' \) | LC_ALL=C sort | nice -n 19 xargs -d '\n' sha256sum) > $O/stage/weights.sha256.tmp \
    && mv $O/stage/weights.sha256.tmp $O/stage/weights.sha256 || { say "STAGE_FAILED weights list"; exit 1; }
fi
grep -Fqf <(cut -d' ' -f1 $D1/out/vbcache-big.sha256 | sort -u) $O/stage/weights.sha256 || { say "STAGE_FAILED the weights differ from task 1711's list"; exit 1; }
say "weights list: $(grep -c . $O/stage/weights.sha256) files"
$SSH -n $BOX "mkdir -p $M/w $M/site $M/vbcache $M/drv $M/in $M/out $M/jobs $M/tmp $M/cache/jit $M/stage" || { say "STAGE_FAILED mkdir"; exit 1; }
git archive c75cccda0748 models/tt_dit models/common models/conftest.py | $SSH $BOX "tar -C $M/w -xf - && ls $M/w/models/tt_dit/vbench_tt/scorer.py > /dev/null" || { say "STAGE_FAILED models tree"; exit 1; }
say "models tree sent"
rs $K/score1758.py $K/box1758.sh $K/asm1758.py $K/clips.txt $BOX:$M/drv/ || { say "STAGE_FAILED drv"; exit 1; }
: > $O/stage/clips.sha256
while IFS=$'\t' read -r tag src sha <&3; do
  [ "$(sha256sum < $src | cut -d' ' -f1)" = $sha ] || { say "STAGE_FAILED clip $tag changed here"; exit 1; }
  rs $src $BOX:$M/in/$tag.mp4 < /dev/null || { say "STAGE_FAILED clip $tag"; exit 1; }
  echo "$sha  in/$tag.mp4" >> $O/stage/clips.sha256
done 3< $K/picks.tsv
[ "$(grep -c . $O/stage/clips.sha256)" = 4 ] || { say "STAGE_FAILED clips list has $(grep -c . $O/stage/clips.sha256) lines"; exit 1; }
rs $O/stage/clips.sha256 $O/stage/weights.sha256 $D1/out/plan.tsv $D1/out/want.files $D1/out/fix.files $D1/out/fix.list $D1/out/fix.tar.xz $BOX:$M/stage/ || { say "STAGE_FAILED small stage files"; exit 1; }
say "drivers, clips and lists sent"
rs $D1/site/ $BOX:$M/site/ || { say "STAGE_FAILED site"; exit 1; }
say "site sent"
rs --exclude __pycache__ $D1/vbcache/ $BOX:$M/vbcache/ || { say "STAGE_FAILED weights"; exit 1; }
say "weights sent"
rs $D1/out/delta.tar.xz $BOX:$M/stage/ || { say "STAGE_FAILED delta"; exit 1; }
say "build archive sent; the assembly waits for a CPU share of the box lock"
$TTP lock --cpu --timeout 2400 $BOX -- $SSH -n $BOX "cd $M && sha256sum -c --quiet stage/clips.sha256 && bash drv/box1758.sh asm && echo CLIPS_OK && /mnt/raid/smarton/fasth3-score/venv/bin/python -V && df -h --output=avail /mnt/raid | tail -n 1"; r=$?
say "assembly rc $r"
exit $r
