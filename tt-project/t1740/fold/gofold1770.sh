#!/bin/bash
# gofold1770.sh: on the project host. Stages task 1770's small files (about 45 MB: the render driver ref1770.py, the
# job script, the venv's requirements list, the sha256 lists, the prompt, the start picture, the start noise of our
# tree's call and the text conditioning of task 1740's fp32 render) into the new folder /mnt/raid/smarton/fasth3-t1770fold
# on yyz2-d26u08, each ssh or rsync under `ttp lock --cpu yyz2-d26u08`, and starts jobfold1770.sh there detached
# (ttp detach --remote). `gofold1770.sh stage` stages only. Nothing is signalled anywhere.
set -eu
R=/home/smarton/fasth3/tt-metal
TTP=$R/tt-project/harness/bin/ttp
D=/home/smarton/fasth3/data/t1740/fold/stage
H=yyz2-d26u08; T=/mnt/raid/smarton/fasth3-t1770fold
I=/home/smarton/fasth3/data/t1185/inputs
N=/home/smarton/fasth3/data/t1420/noise-s44
X=/home/smarton/fasth3/data/t1740/fold/c31-out/text-state.pt
rm -rf $D; mkdir -p $D/bin $D/in/noise-s44
cp $R/tt-project/t1740/fold/ref1770.py $R/tt-project/t1740/fold/jobfold1770.sh $R/tt-project/t1420/exabox/requirements-ref.txt $D/bin/
grep -E '  \./((transformer|vae|audio_vae|audio_scheduler|scheduler|processor|tokenizer)/|model_index\.json$)' /home/smarton/models/minimax-h3/SHA256SUMS > $D/bin/SHA256SUMS.parts
[ "$(grep -c . $D/bin/SHA256SUMS.parts)" = 37 ] || { echo "gofold1770: the parts list has not 37 lines"; exit 3; }
grep '  minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors$' /home/smarton/models/lightx2v-h3-turbo/SHA256SUMS > $D/bin/SHA256SUMS.lx
[ "$(grep -c . $D/bin/SHA256SUMS.lx)" = 1 ] || { echo "gofold1770: no line for the fl2v v1.3 adapter"; exit 3; }
cp /home/smarton/models/minimax-h3/modular_model_index.json $D/bin/
cp $I/ex4-prompt.txt $I/ex4-first.png $X $D/in/
cp $N/condition.pt $N/video.pt $N/audio.pt $N/noise.json $D/in/noise-s44/
echo "f5588a0c87f713f742cd9410839738e18497f71f04b85a602cc29cbedc48c085  $D/in/ex4-prompt.txt" | sha256sum -c --quiet
echo "fa775f75695ceac3a41b5248808690089600e5eb3661428791af86c8fcee7ba9  $D/in/ex4-first.png" | sha256sum -c --quiet
echo "eb3dd7ee0a7c02b45040f290e92e31e4f344b19aecb0d0274b0e592c90825d5b  $D/in/text-state.pt" | sha256sum -c --quiet
(cd $D && find bin in -type f | sort | xargs sha256sum > MANIFEST.sha256)
echo "gofold1770: $(grep -c . $D/MANIFEST.sha256) files staged locally, $(du -s --block-size=1M $D | cut -f1) MB"
$TTP lock --cpu $H -- timeout 280 rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=12" $D/ $H:$T/
$TTP lock --cpu $H -- timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=12 $H "cd $T && sha256sum -c --quiet MANIFEST.sha256 && echo staged-ok && ls"
[ "${1:-}" = stage ] && exit 0
$TTP lock --cpu $H -- $TTP detach --remote $H --dir $T/detach fold1770 -- bash $T/bin/jobfold1770.sh
