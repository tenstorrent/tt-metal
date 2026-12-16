#!/bin/bash
# Task 1986: decode the authors' audio latent after their pass 1 (the stage whose sound the device keeps as served) on yyz2-c31u02,
# CPU only, nice 19, with task 1981's decoder as it is. Output: $R/erosmax-fast-authors-p1-momo-s42-denorm.npy.
set -eu
K=/home/smarton/fasth3/tt-metal/tt-project/t1981; H=yyz2-c31u02; B=/mnt/raid/smarton/fasth3-t1735; R=$B/t1986/authors-p1-dec; V=/mnt/raid/smarton/fasth3-t1895
S="ssh -o BatchMode=yes -o ConnectTimeout=12"; L=erosmax-fast-authors-p1-momo-s42
$S $H "mkdir -p $R"
rsync -a -e "$S" $K/dec1981.py /home/smarton/fasth3/data/t1940/rec/s42/p1-latent-audio.npy $H:$R/
$S $H "cd $R && nice -n 19 $V/venv/bin/python -I dec1981.py $V/parts/minimax-h3/audio_vae p1-latent-audio.npy $R $L > dec.log 2>&1; echo rc=\$? >> dec.log; grep -c 'T1981 dec' dec.log; tail -n 3 dec.log | cut -c1-300; ls -la $R | cut -c1-200"
