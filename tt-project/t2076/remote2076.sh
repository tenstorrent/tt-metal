#!/bin/bash
# Task 2076: copy the two saved wavs and asr2076.py to yyz2-c31u02, read them there, copy the result back, remove the remote folder.
# Every remote command goes through ttp lock --cpu. Log: /home/smarton/fasth3/data/t2076/saved/asr2076.log
cd /home/smarton/fasth3/tt-metal || exit 1
TTP=tt-project/harness/bin/ttp
H=yyz2-c31u02
R=/mnt/raid/smarton/fasth3-t1735
S=/home/smarton/fasth3/data/t2076/saved
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
set -x
$TTP lock --cpu $H -- rsync -a -e "$SSH" /home/smarton/fasth3/data/t2069/out/coarse1/control-s42.wav /home/smarton/fasth3/data/t2069/out/coarse1/coarse-s42.wav tt-project/t2076/asr2076.py $H:$R/t2076/ || exit 3
$TTP lock --cpu $H -- $SSH $H "cd $R/t2076 && sha256sum control-s42.wav coarse-s42.wav && HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 19 $R/venv/bin/python -I asr2076.py $R/dl-whisper $R/t2076/asr2076.json dense=control-s42.wav coarse=coarse-s42.wav" || exit 4
$TTP lock --cpu $H -- rsync -a -e "$SSH" $H:$R/t2076/asr2076.json $S/ || exit 5
echo T2076 REMOTE DONE
