#!/bin/bash
# Task 1417: copy what a CPU reference render of the authors' code needs from blx04 to a Beanfield box (order of msg 3618:
# the renders move off blx04). Files only under /home/smarton/fasth3-ref1417 there; no token or key goes to the box.
# usage: [BF_STATE=<kept state folder of a clip>] [BF_EXTRA="<unet file> ..."] bfpush1417.sh <ssh alias> <arms file>
# markers on the box: small.done (code, ComfyUI tree, venv), push.done (weights, BF_STATE), push2.done (BF_EXTRA).
# exit: 0 all there; else the failing rsync's or ssh's code (12, 30 and 255 are worth a retry: rsync goes on where it stopped).
set -u
BOX=$1; ARMS=$2
B=/home/smarton/fasth3-ref1417
R=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t1125
M=/home/smarton/fasth3/data/t1412/comfy-models
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=6"
say() { echo "$(date -u +%FT%TZ) $BOX $*"; }
put() {  # put [-L] <remote path> <rsync sources and options...>
  local opt=-a to rc
  if [ "$1" = -L ]; then opt=-aL; shift; fi
  to=$1; shift
  ionice -c3 nice -n 19 rsync $opt --bwlimit=${BF_BW:-25000} --partial-dir=.rsync-partial -e "$SSH" "$@" "$BOX:$to"; rc=$?
  if [ $rc -ne 0 ] && [ $rc -ne 24 ]; then say "rsync to $to failed rc $rc"; exit $rc; fi
}
$SSH "$BOX" "mkdir -p $B/code/t1094 $B/in $B/models $B/ref $B/tmp $B/home $B/job" || exit 255
put -L $B/code/ "$R/tt-project/t1417/ref1417.py" "$R/tt-project/t1412/ref1412.py" "$R/tt-project/t1417/bf1417.sh" "$R/tt-project/t1417/devnoise1417.py"
put -L $B/code/t1094/ "$R"/tt-project/t1094/*.py
put -L $B/in/ /home/smarton/fasth3/data/t1124/ex4-prompt.txt /home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg
$SSH "$BOX" "[ -e $B/arms.txt ]" || put -L $B/arms.txt "$ARMS"
say "code, inputs and arms there"
put $B/comfyui/ "$D/comfyui/"
put $B/comfy-venv/ "$D/comfy-venv/"
$SSH "$BOX" "touch $B/small.done" || exit 255
say "ComfyUI tree and venv there (small.done)"
put -L $B/models/ "$M/minimax_h3_video_vae_fp16.safetensors" "$M/minimax_h3_audio_vae_fp32.safetensors" \
  /home/smarton/fasth3/data/t1037/dl-weights/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors
put -L $B/models/ /home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
say "unet there"
put -L $B/models/ "$M/qwen3vl_32b_minimax_h3_bf16.safetensors"
if [ -n "${BF_STATE:-}" ]; then
  for pass in 1 2; do  # twice: a forward that landed during the first pass comes with the second
    put "$B/ref/$(basename "$BF_STATE")/" --exclude=run.log --exclude=pieces.log --exclude=projection.txt --exclude=chain-start "$BF_STATE/"
    [ $pass = 1 ] && sleep 20
  done
  say "state of $(basename "$BF_STATE") there: $(ls "$BF_STATE" | grep -c -- '-fwd-[0-9]*\.json$') forwards kept on blx04 at the copy"
fi
$SSH "$BOX" "touch $B/push.done" || exit 255
say "weights there (push.done)"
for f in ${BF_EXTRA:-}; do put -L $B/models/ "$f"; done
$SSH "$BOX" "touch $B/push2.done" || exit 255
say "all there (push2.done)"
