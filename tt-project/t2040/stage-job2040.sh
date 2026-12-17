#!/bin/bash
# Task 2040, job j3: send the job's own files again to the ErosMax lane of yyz2-c21u08 (CPU only, no device): the
# driver got job j3 after the tree was staged. The tree there stays tree-d6bd9cd803a3 (the branch head b4aecc31cfea
# differs from it by a comment and a test). Then reads back: hashes against the local files, the body's syntax and
# the collect-only check of job j3.
#   ttp lock --cpu yyz2-c21u08 -- bash tt-project/t2040/stage-job2040.sh
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t2040; H=tt-project/t2040
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30"
F="$H/drive2040.py $H/fasth3_ab.py $H/run2040-box.sh"
scp -q -o BatchMode=yes -o ConnectTimeout=30 $F $BOX:$Q/job/ || { echo "stage-job2040: scp job failed"; exit 7; }
LOCAL=$(sha256sum $F | cut -c1-16 | tr '\n' ' ')
REMOTE=$($SSH $BOX "cd $Q && sha256sum job/drive2040.py job/fasth3_ab.py job/run2040-box.sh | cut -c1-16 | tr '\n' ' '")
[ "$LOCAL" = "$REMOTE" ] || { echo "stage-job2040: hashes differ: $LOCAL / $REMOTE"; exit 7; }
echo "stage-job2040: job files on $BOX, hashes equal ($LOCAL)"
$SSH $BOX "cd $Q && bash -n job/run2040-box.sh && echo 'body syntax ok'; cut -c1-12 $T/tree-d6bd9cd803a3/COMMIT; nice -n 19 timeout 240 bash job/run2040-box.sh 570 j3-0 check 2>&1 | tail -n 6 | cut -c1-240; rm -rf $Q/out/j3/check; ls $Q/out/j3 2> /dev/null | wc -l; df --output=avail -BG /mnt/raid | tail -n 1"
