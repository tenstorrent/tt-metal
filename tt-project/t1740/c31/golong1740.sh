#!/bin/bash
# Task 1740, the 07:45 PST update's step 4: the authors' code with adapter v1.3 on yyz2-c31u02's CPUs at a longer
# length (fp32, hedgehog ex4 start picture, seed 44, state kept after each forward). Usage: golong1740.sh <frames> [stage]
# Makes the start noise of that length with the ltx-rt tree's own call (noise1420.py, as task 1420 did for 107 frames),
# stages it and joblong1740.sh into our folder on the box, and starts the job detached at nice 19. One render a host:
# the job itself waits while another render or decode of ours runs there. No sudo, nothing outside our folder.
set -u
NF=${1:?frames}; R=/home/smarton/fasth3/tt-metal; H=yyz2-c31u02; T=/mnt/raid/smarton/fasth3-t1740
D=/home/smarton/fasth3/data/t1740/stage-long; N=$D/in/noise-n$NF-s44
D0=/home/smarton/fasth3/data/t1420; TREE=$D0/tree-74d30a3909cd
S="ssh -o BatchMode=yes -o ConnectTimeout=12"
mkdir -p $D/bin $D/home
if [ ! -f $N/noise.json ]; then
  env -i PATH=/usr/bin:/bin HOME=$D/home LANG=C.UTF-8 TTP_TASK_ID=1740 TTP_NO_DEVICE=1 TT_VISIBLE_DEVICES= \
    $R/tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I $R/tt-project/t1420/noise1420.py \
    --tree $TREE --commit 74d30a3909cd --seed 44 --num-frames $NF --out $N > $D/noise-n$NF.log 2>&1 \
    || { echo "golong1740: the start noise of $NF frames could not be made, log $D/noise-n$NF.log"; exit 6; }
fi
cp $R/tt-project/t1740/c31/joblong1740.sh $D/bin/
(cd $D && find bin/joblong1740.sh in/noise-n$NF-s44 -type f | sort | xargs sha256sum > MANIFEST-n$NF.sha256)
echo "golong1740: $(grep -c . $D/MANIFEST-n$NF.sha256) files staged locally, $(du -s --block-size=1M $N | cut -f1) MB of noise"
ttp lock --cpu $H -- timeout 250 rsync -a -e "$S" --relative $D/./bin/joblong1740.sh $D/./in/noise-n$NF-s44 $D/./MANIFEST-n$NF.sha256 $H:$T/ || exit 1
ttp lock --cpu $H -- timeout 60 $S $H "cd $T && sha256sum -c --quiet MANIFEST-n$NF.sha256 && echo staged-ok && ls bin in && awk '/^MemAvailable:/ {print int(\$2 / 1048576) \" GB available\"}' /proc/meminfo && cut -d' ' -f1-3 /proc/loadavg; ls stop 2>/dev/null; true" | tee $D/staged-n$NF.txt; grep -q staged-ok $D/staged-n$NF.txt || exit 1
[ "${2:-}" = stage ] && exit 0
ttp lock --cpu $H -- ttp detach --remote $H --dir $T/detach ${LXNAME:-lxlong$NF} -- env NF=$NF NEED_GB=${NEED_GB:-240} bash $T/bin/joblong1740.sh
