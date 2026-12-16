#!/bin/bash
# t2010: stage the driver, the box job body and the prompt on yyz2-c21u08's FastH3 lane (small files only, no weights, no device).
set -uo pipefail
D=/home/smarton/fasth3/tt-metal/tt-project/t2010; T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t2010; BOX=yyz2-c21u08
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30"
$SSH $BOX "mkdir -p $Q/job $Q/in $Q/cwd $Q/tmp $Q/out && cat $T/t2003/job.env > $Q/job.env.new && grep -q '^TT_METAL_HOME=$T/build-91b739f8f40b' $Q/job.env.new && mv $Q/job.env.new $Q/job.env" || { echo "stage2010: job.env"; exit 7; }
scp -q -o BatchMode=yes -o ConnectTimeout=30 $D/drive2010.py $D/fasth3_ab.py $D/run2010-box.sh $BOX:$Q/job/ || exit 7
scp -q -o BatchMode=yes -o ConnectTimeout=30 /home/smarton/fasth3/data/t2001/in/prompt.txt $BOX:$Q/in/ || exit 7
$SSH $BOX "cd $Q && sha256sum job/drive2010.py job/fasth3_ab.py job/run2010-box.sh in/prompt.txt | cut -c1-16,65-; cat job.env | cut -c1-200; bash -n job/run2010-box.sh && echo syntax ok; df -h /mnt/raid | tail -1"
echo "stage2010 done"
