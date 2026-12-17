#!/bin/bash
# Task 2021: the job folder on FastH3's lane of yyz2-c21u08 (driver, task 1998's driver and fasth3_ab.py beside it, the
# job body, the two input files, job.env as task 2003's), hashes compared, then the body's collect-only check.
#   bash stage2021-box.sh [tree 12 hex]      (default: the measure tree db9c8dcfac1f)
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t2021; H=tt-project/t2021; IN=/home/smarton/fasth3/data/t1912/in
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30"
F="$H/drive2021.py $H/drive1998.py $H/fasth3_ab.py $H/run2021-box.sh"
for f in $F $IN/home.png $IN/prompt.txt; do [ -s $f ] || { echo "stage2021: missing $f"; exit 3; }; done
$SSH $BOX "mkdir -p $Q/job $Q/in $Q/cwd $Q/tmp $Q/out && cat $T/t2003/job.env > $Q/job.env.new && grep -q '^TT_METAL_HOME=$T/build-91b739f8f40b' $Q/job.env.new && mv $Q/job.env.new $Q/job.env" || { echo "stage2021: folders or job.env failed"; exit 7; }
scp -q -o BatchMode=yes -o ConnectTimeout=30 $F $BOX:$Q/job/ || { echo "stage2021: scp job failed"; exit 7; }
scp -q -o BatchMode=yes -o ConnectTimeout=30 $IN/home.png $IN/prompt.txt $BOX:$Q/in/ || { echo "stage2021: scp in failed"; exit 7; }
LOCAL=$(sha256sum $F $IN/home.png $IN/prompt.txt | cut -c1-16 | tr '\n' ' ')
REMOTE=$($SSH $BOX "cd $Q && sha256sum job/drive2021.py job/drive1998.py job/fasth3_ab.py job/run2021-box.sh in/home.png in/prompt.txt | cut -c1-16 | tr '\n' ' '")
[ "$LOCAL" = "$REMOTE" ] || { echo "stage2021: hashes differ: local $LOCAL remote $REMOTE"; exit 6; }
echo "stage2021: 6 files on $BOX:$Q, hashes equal ($LOCAL)"
$SSH $BOX "cd $Q && bash -n job/run2021-box.sh && echo 'body syntax ok'; cut -c1-120 job.env; nice -n 19 timeout 240 bash job/run2021-box.sh 570 retime2-0 check ${1:-} 2>&1 | tail -n 4 | cut -c1-240; rm -rf $Q/out/retime/check; df --output=avail -BM /mnt/raid | tail -n 1"
