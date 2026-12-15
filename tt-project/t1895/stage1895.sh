#!/bin/bash
echo "$0: STOP: yyz2-d30u08 is no longer ours (owner's word, 2026-12-15, message id 6290). This script names that box: give it a new box before it runs." >&2; exit 3
# stage1895.sh [OUT]: copies task 1895's rig to yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1895 (small files only,
# CPU only, plain rsync over ssh) and checks every copy by sha256. OUT (default the acceptance data folder) holds
# what prep1895.py made: frames/*.png, cases1895.json, FIXTURES.json, and MANIFEST.json when it exists.
# job.env is the box's own t1882/job.env, copied on the box (TT_METAL_HOME in it; never printed).
R=/home/smarton/fasth3/tt-metal/tt-project/t1895
OUT=${1:-/home/smarton/fasth3/data/flash-sol/a-fl-acceptance}
T=/mnt/raid/smarton/fasth3-d30u08; K=$T/t1895
E="ssh -o BatchMode=yes -o ConnectTimeout=12"
timeout 60 $E yyz2-d30u08 "mkdir -p $K/frames $K/tasks $K/jobs $K/rows && { [ -s $K/job.env ] || cp $T/t1882/job.env $K/job.env; }" || { echo "stage: no answer"; exit 1; }
timeout 240 rsync -a -e "$E" $R/box/drive1895.py $R/box/job1895.sh $R/box/r1895.sh $R/box/libs1895.sh $R/box/watch.sh $R/box/rows1895.sh $R/acc1895.py $R/RULE.json yyz2-d30u08:$K/ || { echo "stage: kit copy rc $?"; exit 1; }
timeout 120 rsync -a -e "$E" $R/box/tasks/ yyz2-d30u08:$K/tasks/ || { echo "stage: tasks copy rc $?"; exit 1; }
timeout 240 rsync -a -e "$E" $OUT/frames/ yyz2-d30u08:$K/frames/ || { echo "stage: frames copy rc $?"; exit 1; }
m=; [ -s $OUT/MANIFEST.json ] && m=$OUT/MANIFEST.json
timeout 120 rsync -a -e "$E" $OUT/cases1895.json $OUT/FIXTURES.json $m yyz2-d30u08:$K/ || { echo "stage: cases copy rc $?"; exit 1; }
here=$( (cd $R/box && sha256sum drive1895.py job1895.sh r1895.sh libs1895.sh watch.sh rows1895.sh tasks/*.env; cd $R && sha256sum acc1895.py RULE.json; cd $OUT && sha256sum frames/*.png cases1895.json FIXTURES.json ${m:+MANIFEST.json}) | LC_ALL=C sort -k2)
there=$(timeout 60 $E yyz2-d30u08 "cd $K && sha256sum drive1895.py job1895.sh r1895.sh libs1895.sh watch.sh rows1895.sh tasks/*.env acc1895.py RULE.json frames/*.png cases1895.json FIXTURES.json ${m:+MANIFEST.json} | LC_ALL=C sort -k2")
[ -n "$here" ] && [ "$here" = "$there" ] && echo "STAGED1895 $(echo "$here" | wc -l) files match by sha256, list sha256 $(echo "$here" | sha256sum | cut -c1-64)" || { echo "STAGE MISMATCH"; diff <(echo "$here") <(echo "$there") | head; exit 1; }
