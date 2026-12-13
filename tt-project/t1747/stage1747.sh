#!/bin/bash
# t1747, blx04 side: stage the landed tip's tree, the job script, the driver and the tasks file on yyz2-d35u02 (CPU and
# disk only: no device; run it as `ttp lock --cpu yyz2-d35u02 -- stage1747.sh <commit>` so no copy runs beside a device
# job). The tree is hard-linked on the box against tree-a03c58046a92, so only the changed files cross the copy queue.
# The commit must have the box's build key 7521c0d87053: the job then runs on the tip's own build.
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; G=/home/smarton/fasth3/tt-metal
S=/home/smarton/fasth3/data/t1747/stage; BOX=yyz2-d35u02; T=/mnt/raid/smarton/fasth3-d35u02; BASE=tree-a03c58046a92
C=$(git -C $G rev-parse --verify "${1:?commit}^{commit}"); K=7521c0d87053
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
[ "$($P/harness/bin/fasth3-build --key $C)" = $K ] || git -C $G diff --quiet $K $C -- ttnn tt_metal runtime \
  || { echo "stage: $C does not have build key $K"; exit 3; }
W=$S/tree-${C:0:12}
if [ ! -e $W/COMMIT ]; then
  rm -rf $W.new; mkdir -p $W.new
  git -C $G archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
  echo $C > $W.new/COMMIT; mv $W.new $W
fi
# the base tree's times on every file: with equal content (-c) and equal times the box hard-links, nothing is copied
TS=$($SSH $BOX stat -c %Y $T/$BASE/pytest.ini); case $TS in ''|*[!0-9]*) echo "stage: no time from $T/$BASE"; exit 3 ;; esac
find $W -exec touch -h -d @$TS {} +
mkdir -p $S/in/t1747 $S/tasks $S/bin
cp $P/t1738/drive_flash1738.py $S/in/t1747/
sed 's#in/drive_flash\.py#in/t1747/drive_flash1738.py#g; s/job1731/job1747/g' $P/t1731/job1731.sh > $S/bin/job1747.sh; chmod 755 $S/bin/job1747.sh
[ "$(grep -c 'in/t1747/drive_flash1738.py' $S/bin/job1747.sh)" = 3 ] || { echo "stage: job1747.sh does not name the driver 3 times"; exit 3; }
printf 'T1588_TREE=tree-%s\nT1713_DENSE=2048\nT1713_PAD=n:0:L,b:0:L:B,c:0:B,q:0:L:P,r:0:L:P:B\n' ${C:0:12} > $S/tasks/t1747-tip.env
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
"${RS[@]}" -c --link-dest=$T/$BASE --stats $W/ $BOX:$T/tree-${C:0:12}/ | grep -E 'Total transferred file size|Number of regular files transferred|Total bytes sent'
"${RS[@]}" $S/in/t1747 $BOX:$T/in/; "${RS[@]}" $S/bin/job1747.sh $BOX:$T/bin/; "${RS[@]}" $S/tasks/t1747-tip.env $BOX:$T/tasks/
$SSH $BOX "cd $T && cat tree-${C:0:12}/COMMIT && ls -l bin/job1747.sh in/t1747/drive_flash1738.py tasks/t1747-tip.env | cut -c1-120 && grep -c '# READY1205' in/t1747/drive_flash1738.py && ls -d build-$K DONE-check && sha256sum tree-${C:0:12}/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py | cut -c1-16"
sha256sum $W/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py | cut -c1-16
echo "STAGED ${C:0:12} on $BOX"
