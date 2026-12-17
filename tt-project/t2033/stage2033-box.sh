#!/bin/bash
# t2033: stage the 2019 driver, the 2033 box job body and the inputs on yyz2-c21u08's lane folder (small files; inputs copied box-side from t2019's).
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); K=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t2019/tt-project/t2019; T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t2033; BOX=yyz2-c21u08
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30"
$SSH $BOX "mkdir -p $Q/job $Q/in $Q/cwd $Q/tmp $Q/out && cp -n $T/t2019/in/* $Q/in/ && sed 's#^TT_METAL_HOME=.*#&#' $T/t2019/job.env > $Q/job.env.new && grep -q '^TT_METAL_HOME=$T/build-91b739f8f40b' $Q/job.env.new && mv $Q/job.env.new $Q/job.env" || { echo "stage2033: job.env"; exit 7; }
scp -q -o BatchMode=yes -o ConnectTimeout=30 $K/drive2019.py $K/fasth3_ab.py $D/run2033-box.sh $BOX:$Q/job/ || exit 7
$SSH $BOX "cd $Q && (cd job && sha256sum drive2019.py fasth3_ab.py run2033-box.sh | cut -c1-16,65-; cd ../in && sha256sum ex4.png ex4.txt home.png home.txt | cut -c1-16,65-); bash -n job/run2033-box.sh && echo syntax ok; cut -c1-100 job.env; df -BM --output=avail /mnt/raid | tail -1"
( cd $K && sha256sum drive2019.py fasth3_ab.py; cd $D && sha256sum run2033-box.sh | cut -c1-16,65- ); echo "stage2033 done"
