#!/bin/bash
# Task 2073, phase voice1: copy the arms' wavs to the reader host (slow link: rsync, resumable), then read them.
# The first try's copy was cut at 120 s (only `first` whole), so these go under new names (v1b-*) into rows-voice1b.jsonl.
set -u
S=/home/smarton/fasth3/data/t2073/stage-v1b; H=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1735/t2073
O="-o BatchMode=yes -o ConnectTimeout=12"
timeout 900 rsync -L --partial --inplace -e "ssh $O" $S/v1b-*.wav $H:$R/in/ || { echo "COPY FAILED rc=$?"; exit 3; }
echo "COPY DONE $(date +%H:%M:%S)"
ssh $O $H "cd $R/in && sha256sum v1b-*.wav | cut -c1-16,65-"
ssh $O $H "bash $R/run2073.sh rows-voice1b.jsonl voice1-plain=v1b-plain.wav voice1-last=v1b-last.wav voice1-nokf=v1b-nokf.wav voice1-plainboth=v1b-plainboth.wav"
