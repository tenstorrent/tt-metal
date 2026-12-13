#!/bin/bash
# go1740.sh: on the project host. Stages task 1740's small files (13 MB: the render driver, the job script, the sha256
# lists, the prompt, the start picture, the start noise of our tree's call) into the new folder
# /mnt/raid/smarton/fasth3-t1740 on yyz2-c31u02, each ssh or rsync under `ttp lock --cpu yyz2-c31u02`, and starts
# job1740.sh there detached (ttp detach --remote). `go1740.sh stage` stages only. Nothing is signalled anywhere.
set -eu
R=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t1740/stage-c31
H=yyz2-c31u02; T=/mnt/raid/smarton/fasth3-t1740
I=/home/smarton/fasth3/data/t1185/inputs
N=/home/smarton/fasth3/data/t1420/noise-s44
rm -rf $D; mkdir -p $D/bin $D/in/noise-s44
cp $R/tt-project/t1420/ref1420.py $R/tt-project/t1740/c31/job1740.sh $D/bin/
grep ' ./transformer/' $R/tt-project/t1420/bean/SHA256SUMS.h3-parts > $D/bin/SHA256SUMS.transformer
[ "$(grep -c . $D/bin/SHA256SUMS.transformer)" = 16 ] || { echo "go1740: the transformer list has not 16 lines"; exit 3; }
grep '  minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors$' /home/smarton/models/lightx2v-h3-turbo/SHA256SUMS > $D/bin/SHA256SUMS.lx
[ "$(grep -c . $D/bin/SHA256SUMS.lx)" = 1 ] || { echo "go1740: no line for the fl2v v1.3 adapter"; exit 3; }
cp /home/smarton/models/minimax-h3/modular_model_index.json $D/bin/
cp $I/ex4-prompt.txt $I/ex4-first.png $D/in/
cp $N/condition.pt $N/video.pt $N/audio.pt $N/noise.json $D/in/noise-s44/
echo "f5588a0c87f713f742cd9410839738e18497f71f04b85a602cc29cbedc48c085  $D/in/ex4-prompt.txt" | sha256sum -c --quiet
echo "fa775f75695ceac3a41b5248808690089600e5eb3661428791af86c8fcee7ba9  $D/in/ex4-first.png" | sha256sum -c --quiet
(cd $D && find bin in -type f | sort | xargs sha256sum > MANIFEST.sha256)
echo "go1740: $(grep -c . $D/MANIFEST.sha256) files staged locally, $(du -s --block-size=1M $D | cut -f1) MB"
ttp lock --cpu $H -- timeout 250 rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=12" $D/ $H:$T/
ttp lock --cpu $H -- timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=12 $H "cd $T && sha256sum -c --quiet MANIFEST.sha256 && echo staged-ok && ls"
[ "${1:-}" = stage ] && exit 0
ttp lock --cpu $H -- ttp detach --remote $H --dir $T/detach lx1740 -- bash $T/bin/job1740.sh
