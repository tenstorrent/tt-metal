#!/bin/bash
# Task 1998: put the job's own files on the ErosMax lane of yyz2-c21u08 (CPU only, no device, no weights, no tree):
#   bash stage1998-box.sh
# job/ (driver, fasth3_ab.py, body), in/ (home.png, prompt.txt: about 0.9 MB), job.env (the lane's build as TT_METAL_HOME).
# Then reads back: hashes against the local files, the body's syntax, the collect-only check, the free room.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t1998; H=tt-project/t1998; IN=/home/smarton/fasth3/data/t1912/in
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30"
F="$H/drive1998.py $H/fasth3_ab.py $H/run1998-box.sh"
for f in $F $IN/home.png $IN/prompt.txt; do [ -s $f ] || { echo "stage1998: missing $f"; exit 3; }; done
$SSH $BOX "mkdir -p $Q/job $Q/in $Q/cwd $Q/tmp $Q/out && cat $T/t2003/job.env > $Q/job.env.new && grep -q '^TT_METAL_HOME=$T/build-91b739f8f40b' $Q/job.env.new && mv $Q/job.env.new $Q/job.env" || { echo "stage1998: folders or job.env failed"; exit 7; }
scp -q -o BatchMode=yes -o ConnectTimeout=30 $F $BOX:$Q/job/ || { echo "stage1998: scp job failed"; exit 7; }
scp -q -o BatchMode=yes -o ConnectTimeout=30 $IN/home.png $IN/prompt.txt $BOX:$Q/in/ || { echo "stage1998: scp in failed"; exit 7; }
LOCAL=$(sha256sum $F $IN/home.png $IN/prompt.txt | cut -c1-16 | tr '\n' ' ')
REMOTE=$($SSH $BOX "cd $Q && sha256sum job/drive1998.py job/fasth3_ab.py job/run1998-box.sh in/home.png in/prompt.txt | cut -c1-16 | tr '\n' ' '")
[ "$LOCAL" = "$REMOTE" ] || { echo "stage1998: hashes differ: local $LOCAL remote $REMOTE"; exit 6; }
echo "stage1998: 5 files on $BOX:$Q, hashes equal ($LOCAL)"
$SSH $BOX "cd $Q && bash -n job/run1998-box.sh && echo 'body syntax ok'; cut -c1-120 job.env; nice -n 19 timeout 240 bash job/run1998-box.sh 570 j1-0 check 2>&1 | tail -n 4 | cut -c1-240; rm -rf $Q/out/j1/check; df --output=avail -BM /mnt/raid | tail -n 1"
