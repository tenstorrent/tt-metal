#!/bin/bash
# stage1722f.sh: puts task 1722's encoder split job on f201 (folder /home/smarton/fasth3-f201/t1722): the job script,
# the driver, the two reference wavs of task 1707 and the tree 2e1ce1686eb7, sent with --link-dest against trees on the
# box (by checksum: only changed files cross the shared copy queue). No weights are copied. Copies at nice 19 and idle
# I/O on both ends. Ends with f201/STAGED or f201/STAGE-FAILED.
set -u
BOX=f201; T=/home/smarton/fasth3-f201; Q=$T/t1722; D=/home/smarton/fasth3/data/t1722; F=$D/f201
S=/home/smarton/fasth3/data/t1709/stage/tree-2e1ce1686eb7; PV=/home/smarton/fasth3/private/audio-ref/t1707/in
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
RS=(nice -n 19 ionice -c3 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
say() { echo "stage1722f $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
fail() { say "FAILED: $*"; echo "$*" > $F/STAGE-FAILED; exit 6; }
try() { local n; for n in 1 2 3; do "$@" && return 0; sleep 20; done; return 1; }
mkdir -p $F; rm -f $F/STAGED $F/STAGE-FAILED
try $SSH $BOX "mkdir -p $Q/in $Q/res && [ -d $T/t1707/tree-d9649bb06011 ] && [ -d $T/models/minimax-h3/audio_vae ]" || fail "the lane folder, task 1707's tree or audio_vae on $BOX"
try "${RS[@]}" $D/job/job1722f.sh $D/job/split1722.py $BOX:$Q/ || fail "scripts"
try "${RS[@]}" $PV/ref-a5.wav $PV/ref-a8.wav $BOX:$Q/in/ || fail "wavs"
if $SSH $BOX "[ -e $Q/tree-2e1ce1686eb7/COMMIT ]"; then say "tree already there"; else
  try "${RS[@]}" -c -z --delete --stats --link-dest=$T/t1707/tree-d9649bb06011 --link-dest=$T/tree-2b2e9aef9905 --exclude='__pycache__' $S/ $BOX:$Q/tree-2e1ce1686eb7.part/ > $F/rsync-tree.log 2>&1 || fail "tree: $(tail -n 2 $F/rsync-tree.log | tr '\n' ' ')"
  say "tree sent: $(grep -aE 'Total transferred file size|Number of regular files transferred' $F/rsync-tree.log | tr '\n' ' ')"
  try $SSH $BOX "mv $Q/tree-2e1ce1686eb7.part $Q/tree-2e1ce1686eb7" || fail "tree rename"
fi
E=models/tt_dit/models/audio_vae/minimax_h3/encoder_minimax_h3_audio.py
HERE="$(cut -c1-12 $S/COMMIT) $(cd $S && sha256sum $E | cut -c1-12) $(sha256sum $PV/ref-a5.wav | cut -c1-12) $(sha256sum $PV/ref-a8.wav | cut -c1-12) $(sha256sum $D/job/split1722.py | cut -c1-12)"
THERE=$($SSH $BOX "cd $Q && echo \$(cut -c1-12 tree-2e1ce1686eb7/COMMIT) \$(sha256sum tree-2e1ce1686eb7/$E | cut -c1-12) \$(sha256sum in/ref-a5.wav | cut -c1-12) \$(sha256sum in/ref-a8.wav | cut -c1-12) \$(sha256sum split1722.py | cut -c1-12)")
[ "$HERE" = "$THERE" ] || fail "the files on the box differ: here '$HERE', there '$THERE'"
echo "$(TZ=America/Los_Angeles date '+%H:%M PST') tree 2e1ce1686eb7, driver, wavs: $THERE" > $F/STAGED
say "STAGED $THERE"
