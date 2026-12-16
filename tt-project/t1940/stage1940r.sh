#!/bin/bash
# Task 1940, on blx04: stage the recipe run (bean/rec1940.sh, bean/ref1940.py) to my own folder
# /mnt/raid/smarton/fasth3-t1940 of a Beanfield CPU box (change ledger of that box). CPU-only, through ttp lock --cpu.
#   stage1940r.sh yyz2-c31u02    the conditioning: adds to the decode rig there (its MANIFEST.sha256 is not touched)
#   stage1940r.sh yyz2-c21u08    the recipe: also rig1940.sh with its lists (set-up of venv, comfy, up) and MANIFEST.sha256
set -eu
H=${1:?box}; ROOT=/home/smarton/fasth3/tt-metal; TTP=$ROOT/tt-project/harness/bin/ttp; T=/mnt/raid/smarton/fasth3-t1940
S=/home/smarton/fasth3/data/t1940/rec/stage-$H; IN=/home/smarton/fasth3/data/t1912/in; N=/home/smarton/fasth3/data/t1940/rec/noise
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
mkdir -p "$S/bin" "$S/code" "$S/in/noise"; cd "$ROOT"
cp tt-project/t1940/bean/rec1940.sh "$S/bin/"
cp tt-project/t1940/bean/ref1940.py tt-project/t1094/upscale1094.py tt-project/t1094/h3up_model.py "$S/code/"
cp "$IN/home.png" "$IN/prompt.txt" "$S/in/"
cp "$N"/noise.json "$N"/noise-device.json "$N"/p1-noise-video.npy "$N"/p1-noise-audio.npy "$N"/p2-noise-video.npy "$N"/p2-noise-audio.npy "$S/in/noise/"
(cd "$S" && find bin/rec1940.sh code/ref1940.py code/upscale1094.py code/h3up_model.py in/home.png in/prompt.txt in/noise -type f | sort | xargs sha256sum > MANIFEST-rec.sha256)
if [ "$H" = yyz2-c21u08 ]; then
  cp tt-project/t1940/bean/rig1940.sh "$S/bin/"
  cp tt-project/t1437/requirements.txt tt-project/t1437/comfyui.sha256 "$S/code/"
  (cd "$S" && find bin code in -type f | sort | xargs sha256sum > MANIFEST.sha256)
fi
timeout 120 "$TTP" lock --cpu $H -- $SSH $H "mkdir -p $T/detach $T/rec && df -BG --output=avail /mnt/raid | tail -n 1" < /dev/null
t=$(date +%s)
timeout 900 "$TTP" lock --cpu $H -- "$TTP" copy -- rsync -a --partial -e "$SSH" "$S/" "$H:$T/" < /dev/null
timeout 120 "$TTP" lock --cpu $H -- $SSH $H "cd $T && sha256sum -c --quiet MANIFEST-rec.sha256 && echo STAGED \$(wc -l < MANIFEST-rec.sha256) files ok on \$(hostname -s)" < /dev/null
echo "stage1940r: copied to $H in $(($(date +%s) - t)) s"
