#!/bin/bash
# Task 1946, order o973 (user msg 6511): stage the ErosMax weights and tree c43101b15110 on yyz2-c21u08. Run on blx04; no device.
# Writes only under /mnt/raid/smarton/fasth3-c21u08 (tree-c43101b15110, models-t1946, t1946/in). The weights are a hard link of
# task 1936's v1t.safetensors (sha256 equal to blx04's, get.log of that task): no copy, no extra disk.
# df of /mnt/raid is read before and after each step: under 150 G free stops it.
set -euo pipefail
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t1946; S=/home/smarton/fasth3/data
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
free() { $SSH $BOX "df -BG --output=avail /mnt/raid | tail -n 1 | tr -dc 0-9"; }
gate() { f=$(free); echo "free $f G ($1)"; [ "$f" -ge 150 ] || { echo "under 150 G: stop"; exit 75; }; }
gate before
$SSH $BOX "mkdir -p $Q/in $T/tree-c43101b15110 $T/models-t1946/minimax-h3/transformer_ref $Q/in/scene $Q/in/scene-vd"
$SSH $BOX "[ -e $Q/in/v1t.safetensors ] || ln /mnt/raid/smarton/fasth3-t1936/v1t.safetensors $Q/in/v1t.safetensors; stat -c '%s %h' $Q/in/v1t.safetensors"
gate "after weights"
R="nice -n 19 ttp copy -- rsync -a --partial --bwlimit=2000 -e ssh"
$R $S/t1942/tree/ $BOX:$T/tree-c43101b15110/
$SSH $BOX "cd $T/models-t1946/minimax-h3 && for f in ../../models/minimax-h3/* ../../models/minimax-h3/.cache; do [ -e \$f ] && ln -sfn \$f . ; done; true"
$R /home/smarton/models/minimax-h3/transformer_ref/config.json $BOX:$T/models-t1946/minimax-h3/transformer_ref/config.json
$R $S/t1942/in/voiceB-ref.wav $BOX:$Q/in/voiceB-ref.wav
$R $S/t1912/in/home.png $S/t1912/in/prompt.txt $BOX:$Q/in/
$R $S/t1946/scenes/home/ $BOX:$Q/in/scene/
$R $S/t1946/scenes/vd/ $BOX:$Q/in/scene-vd/
gate "after files"
echo STAGE_FILES_DONE
