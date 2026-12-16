#!/bin/bash
# Task 1981: after the chain: reads and pairs of the new clips (plus one record clip and two real recordings as calibration rows)
# on yyz2-c31u02 (CPU only); pairs, raw wavs and rows go to /home/smarton/fasth3/private/audio-artifacts/model/.  bash final1981.sh
set -u
Q=/home/smarton/fasth3/data/t1981; K=/home/smarton/fasth3/tt-metal/tt-project/t1981; P=/home/smarton/fasth3/private/audio-artifacts/model
A=/home/smarton/fasth3/data/t1422/out/srv; L=/mnt/raid/smarton/fasth3-t1735/ls-extract/LibriSpeech/test-clean
args=()
add() { [ -s "$2" ] && args+=("$1=$2"); return 0; }
add erosmax-fast-s44 $Q/out/v1t/audio-p31-s44.npy
add erosmax-4step-s44 $Q/out/v1t/audio-p4-s44.npy
add old-10eros-s44 $Q/out/q7a/audio-q4-s44.npy
add full-h3-s44 $Q/out/base/audio-full50-s44.npy
add full-h3-s42 $Q/out/base/audio-full50-s42.npy
add erosmax-fast-rec-s42 $A/srv-ex4fl-10-f3r1-2e-s42.aud.npy
args+=("real-speech-m=remote:$L/1089/134686/1089-134686-0000.flac" "real-speech-f=remote:$L/121/121726/121-121726-0000.flac")
N=new-$(TZ=America/Los_Angeles date +%H%M%S)
timeout 900 bash $K/stage-read1981.sh $N 32000 --pair erosmax-fast-vs-full-h3-s44=erosmax-fast-s44,full-h3-s44 \
  --pair old-10eros-vs-full-h3-s44=old-10eros-s44,full-h3-s44 --pair erosmax-4step-vs-full-h3-s44=erosmax-4step-s44,full-h3-s44 \
  --pair erosmax-fast-vs-full-h3-s42=erosmax-fast-rec-s42,full-h3-s42 "${args[@]}" || { echo "final1981: read failed"; exit 1; }
mkdir -p $P/raw
cp $Q/reads/$N/pairs/*.wav $P/ 2>/dev/null; cp $Q/reads/$N/raw/*.wav $P/raw/; cp $Q/reads/$N/read.jsonl $P/rows.jsonl
ln -sfn $N $Q/reads/latest
echo "final1981: $(grep -c . $P/rows.jsonl) rows, $(ls $P/*.wav 2>/dev/null | wc -l) pair files in $P"
