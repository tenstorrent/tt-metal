#!/bin/bash
# Task 1981: decode task 1940's audio latents from the authors' transformer on yyz2-c31u02 (CPU only, nice 19), then read them
# with read1981.py beside the device's ErosMax fast clip of seed 42 (hedgehog scene, task 1422's record: another scene and noise).
set -eu
K=/home/smarton/fasth3/tt-metal/tt-project/t1981; H=yyz2-c31u02; B=/mnt/raid/smarton/fasth3-t1735; R=$B/t1981/authors-erosmax-dec; V=/mnt/raid/smarton/fasth3-t1895
S="ssh -o BatchMode=yes -o ConnectTimeout=12"; L=erosmax-fast-authors-momo-s42; DEV=$1
$S $H "mkdir -p $R"
rsync -a -e "$S" $K/dec1981.py /home/smarton/fasth3/data/t1940/rec/s42/p2-latent-audio.npy $H:$R/
$S $H "cd $R && nice -n 19 $V/venv/bin/python -I dec1981.py $V/parts/minimax-h3/audio_vae p2-latent-audio.npy $R $L > dec.log 2>&1; echo rc=\$? >> dec.log; grep -c 'T1981 dec' dec.log; tail -n 3 dec.log | cut -c1-300"
bash $K/stage-read1981.sh authors-erosmax 32000 \
  --pair erosmax-fast-authors-momo-vs-device-hedgehog-s42=$L-denorm,erosmax-fast-device-hedgehog-s42 \
  --pair erosmax-fast-authors-momo-asis-vs-device-hedgehog-s42=$L-asis,erosmax-fast-device-hedgehog-s42 \
  $L-denorm=remote:$R/$L-denorm.npy $L-asis=remote:$R/$L-asis.npy erosmax-fast-device-hedgehog-s42=remote:$DEV
