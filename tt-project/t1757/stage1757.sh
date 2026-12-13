#!/bin/bash
# task 1757: stage on lane yyz2-c21u08 (CPU only; run under `ttp lock --cpu yyz2-c21u08`): the tree of ltx-rt tip
# 3dba04a274bc as <lane>/t1757/tree-3dba04a274bc (hard links against task 1712's tree; the lane's build a29b7b89691c
# serves it: the two differ in ttnn/tt_metal/runtime only by the dispatch kernel fix), the driver of task 1712 unchanged,
# job1757.sh, both1757.sh, the env file, and the LightX2V adapter v1.2 file beside v1.3 (nice 19, ionice idle, 50 MB/s).
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; G=/home/smarton/fasth3/tt-metal
S=/home/smarton/fasth3/data/adapter-v12/stage; BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; BASE=t1712/tree-2714361fe8e8
K=a29b7b89691c; C=$(git -C $G rev-parse --verify "3dba04a274bc^{commit}")
A=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
n=$(git -C $G diff --name-only $K $C -- ttnn tt_metal runtime | grep -vc '^tt_metal/impl/dispatch/kernels/cq_dispatch_subordinate.cpp$' || true)
[ "$n" = 0 ] || { echo "stage: $C changes ttnn, tt_metal or runtime against build $K beyond the dispatch kernel fix"; exit 3; }
for f in $P/t1712/drive1712.py $P/t1757/job1757.sh $P/t1757/both1757.sh $A; do [ -s $f ] || { echo "stage: missing $f"; exit 3; }; done
W=$S/tree-${C:0:12}
if [ ! -e $W/COMMIT ]; then
  rm -rf $W.new; mkdir -p $W.new
  git -C $G archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
  echo $C > $W.new/COMMIT; mv $W.new $W
fi
TS=$($SSH $BOX stat -c %Y $T/$BASE/pytest.ini); case $TS in ''|*[!0-9]*) echo "stage: no time from $T/$BASE"; exit 3 ;; esac
find $W -exec touch -h -d @$TS {} +
rm -rf $S/t1757; mkdir -p $S/t1757/tasks
cp $P/t1712/drive1712.py $P/t1757/job1757.sh $P/t1757/both1757.sh $S/t1757/; chmod 755 $S/t1757/*.sh
printf 'T1593_TREE=tree-%s\nT1700_BUILD=%s\n' ${C:0:12} $K > $S/t1757/tasks/served-${C:0:12}-$K.env
$SSH $BOX "mkdir -p $T/t1757/out $T/t1757/jobs $T/t1757/stop $T/t1757/tasks"
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
"${RS[@]}" -c --link-dest=$T/$BASE --stats $W/ $BOX:$T/t1757/tree-${C:0:12}/ | grep -E 'Total transferred file size|Number of regular files transferred'
"${RS[@]}" -c $S/t1757/ $BOX:$T/t1757/
if [ "${1:-}" != noadapter ]; then
  ionice -c3 "${RS[@]}" --bwlimit=50000 $A $BOX:$T/models/lightx2v-h3-turbo/
fi
$SSH $BOX "cd $T && cat t1757/tree-${C:0:12}/COMMIT && cat t1757/tasks/*.env && grep -c '# READY1205' t1757/drive1712.py && ls t1757 | tr '\n' ' ' \
  && nice -n 19 ionice -c3 sha256sum models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.[23]_768p_bf16.safetensors t1757/drive1712.py t1757/job1757.sh t1757/both1757.sh t1757/tree-${C:0:12}/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py | cut -c1-64,65-200 \
  && ls -l models/lightx2v-h3-turbo/ | cut -c1-140; df -h --output=avail $T | tail -n 1"
echo "blx04 side:"
nice -n 19 sha256sum $A $P/t1712/drive1712.py $P/t1757/job1757.sh $P/t1757/both1757.sh $W/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py | cut -c1-64,65-200
