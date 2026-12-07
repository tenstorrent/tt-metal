#!/bin/bash
# Task 1436, on blx04: copy the small files a CPU reference render of the authors' code needs to a Beanfield box (message
# ids 3618 and 3693: the renders move off blx04): this folder's scripts, the ComfyUI tree's sha256 list, the upscaler code
# of task 1094, the prompt, the start picture and the box's arms. Nothing large goes through the ssh tunnel (0.03-0.2 MB/s
# on 12-07): the box builds its own venv and fetches the ComfyUI tree and the public weights itself (bffetch1436.sh), each
# kept only when its sha256 equals blx04's copy. Files only under /home/smarton/fasth3-ref1436 there; no token or key.
# usage: bfpush1436.sh <ssh alias> <arms file>     exit 0 all there; else the failing rsync's or ssh's code
set -u
BOX=$1; ARMS=$2
B=/home/smarton/fasth3-ref1436
H=$(cd "$(dirname "$0")" && pwd)
R=/home/smarton/fasth3/tt-metal
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=6"
say() { echo "$(date -u +%FT%TZ) $BOX $*"; }
put() {  # put <remote path> <rsync sources...>
  local to=$1 rc n; shift
  for n in 1 2 3; do
    timeout 240 ionice -c3 nice -n 19 rsync -aL --partial-dir=.rsync-partial -e "$SSH" "$@" "$BOX:$to" < /dev/null; rc=$?
    [ $rc = 0 ] && return 0
    say "rsync to $to failed rc $rc (try $n)"; sleep 10
  done
  exit $rc
}
timeout 60 $SSH "$BOX" "mkdir -p $B/code/t1094 $B/in $B/models $B/ref $B/tmp $B/home $B/job" < /dev/null || exit 255
put $B/code/ "$H/ref1436.py" "$H/devnoise1436.py" "$H/bf1436.sh" "$H/bffetch1436.sh" "$H/bfstart1436.sh" "$H/bfgo1436.sh" \
  "$H/bfenc1436.sh" "$H/guard1436.sh" "$H/requirements.txt" "$H/comfyui.sha256"
put $B/code/t1094/ "$R"/tt-project/t1094/*.py
put $B/in/ /home/smarton/fasth3/data/t1124/ex4-prompt.txt /home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg
timeout 60 $SSH "$BOX" "[ -e $B/arms.txt ]" < /dev/null || put $B/arms.txt "$ARMS"
say "code, sha256 list, inputs and arms there"
