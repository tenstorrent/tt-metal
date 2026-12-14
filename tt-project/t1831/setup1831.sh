#!/bin/bash
# t1831: what a job needs on yyz2-d35u02 besides the staged tree and the adapter files (run inside the box lock):
# inputs, arm (a)'s sharpness file, scripts, our own cache folder with links to the lane's shared parts, the env file.
set -u
R=/home/smarton/fasth3/tt-metal; C=$R/tt-project/t1831
BOX=yyz2-d35u02; T=/mnt/raid/smarton/fasth3-d35u02; Q=/mnt/raid/smarton/fasth3-t1831
IN=/home/smarton/fasth3/data/ref-cells-base/in-novel; SA=/home/smarton/fasth3/data/ref-cells-base/out/carry-lx/sharp-a.json
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
[ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d35u02 ] || { echo "the box did not answer"; exit 75; }
$SSH $BOX "mkdir -p $Q/in $Q/out $Q/jobs $Q/cwd $Q/tmp/job $Q/cache/dit/minimax-h3" || exit 75
rsync -a --timeout=120 -e "$SSH" $IN/first.png $IN/last.png $IN/prompt.txt $IN/sheet.png $BOX:$Q/in/ &&
  rsync -a --timeout=60 -e "$SSH" $SA $BOX:$Q/out/ &&
  rsync -a --timeout=60 -e "$SSH" $C/drive1831.py $C/job1831.sh $BOX:$Q/ || { echo "copy of inputs or scripts failed"; exit 3; }
here=$(cd $IN && sha256sum first.png last.png prompt.txt sheet.png)
there=$($SSH $BOX "cd $Q/in && sha256sum first.png last.png prompt.txt sheet.png")
[ "$here" = "$there" ] && echo INPUTS-EQUAL-TO-BLX04 || { echo INPUTS-DIFFER; exit 3; }
$SSH $BOX "echo TT_METAL_HOME=$T/build-7521c0d87053 > $Q/job.env
for e in $T/cache/dit/minimax-h3/*; do n=\$(basename \$e); case \$n in transformer* | comfy*) ;; *) [ -e $Q/cache/dit/minimax-h3/\$n ] || ln -s \$e $Q/cache/dit/minimax-h3/\$n ;; esac; done
ls -l $Q/cache/dit/minimax-h3 | awk 'NR>1 {print \$9, \$10, \$11}' | cut -c1-150; df -BG --output=avail /mnt/raid | tail -n 1"
