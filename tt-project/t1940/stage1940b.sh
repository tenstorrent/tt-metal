#!/bin/bash
# Task 1940, on blx04: stage the reference rig's scripts and the device's decode rows to yyz2-c31u02 (my own folder
# /mnt/raid/smarton/fasth3-t1940, change ledger of that box). CPU-only: every command through ttp lock --cpu.
set -eu
ROOT=/home/smarton/fasth3/tt-metal; TTP=$ROOT/tt-project/harness/bin/ttp; H=yyz2-c31u02; T=/mnt/raid/smarton/fasth3-t1940
S=/home/smarton/fasth3/data/t1940/c31/stage; LAT=/home/smarton/fasth3/data/t1940/c21/out/s42a/lat/base-s42-f243-ja1-c1
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
mkdir -p "$S/bin" "$S/code" "$S/in"; cd "$ROOT"
cp tt-project/t1940/bean/rig1940.sh tt-project/t1940/bean/chain1940b.sh "$S/bin/"
cp tt-project/t1940/bean/xdec1940.py tt-project/t1437/requirements.txt tt-project/t1437/comfyui.sha256 "$S/code/"
# the rows the device's own decode took (index.json: call _decode_video, args rows, 72, 48, 84, 2016)
cp "$LAT/16-08_denoise_refine.a.3.npy" "$S/in/dev-s42.lat.npy"
echo '{"decode_geometry": [72, 48, 84, 2016], "from": "yyz2-c21u08 job a1 of task 1940, seed 42, 243 frames, rows sha a8bed674fceade3f"}' > "$S/in/dev-s42.json"
(cd "$S" && find bin code in -type f | sort | xargs sha256sum > MANIFEST.sha256)
timeout 120 "$TTP" lock --cpu $H -- $SSH $H "mkdir -p $T/detach && df -BG --output=avail /mnt/raid | tail -n 1" < /dev/null
t=$(date +%s)
timeout 900 "$TTP" lock --cpu $H -- "$TTP" copy -- rsync -a --partial -e "$SSH" "$S/" "$H:$T/" < /dev/null
timeout 120 "$TTP" lock --cpu $H -- $SSH $H "cd $T && sha256sum -c --quiet MANIFEST.sha256 && echo STAGED \$(wc -l < MANIFEST.sha256) files ok" < /dev/null
echo "stage1940b: copied in $(($(date +%s) - t)) s"
