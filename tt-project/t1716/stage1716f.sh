#!/bin/bash
# stage1716f.sh: puts task 1716's before/after job on f201 (folder /home/smarton/fasth3-f201/t1716): scripts, task 1707's
# driver and inputs, and the two arm trees (unchanged files are taken from trees already on the box).
# Copies at nice 19 and idle I/O on both ends. Ends with f201/STAGED (ok) or f201/STAGE-FAILED.
set -u
BOX=f201; T=/home/smarton/fasth3-f201; Q=$T/t1716; D=/home/smarton/fasth3/data/t1716; S=$D/stage; F=$D/f201
PV=/home/smarton/fasth3/private/audio-ref/t1707; IN=/home/smarton/fasth3/data/t1663/stage/in/t1663
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
RS=(nice -n 19 ionice -c3 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
say() { echo "stage1716f $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
fail() { say "FAILED: $*"; echo "$*" > $F/STAGE-FAILED; exit 6; }
try() { local n; for n in 1 2 3; do "$@" && return 0; sleep 20; done; return 1; }
mkdir -p $F; rm -f $F/STAGED $F/STAGE-FAILED
try $SSH $BOX "mkdir -p $Q/in/t1663 $Q/res && [ -d $T/tree-2b2e9aef9905 ] && [ -d $T/models/lightx2v-h3-turbo ] && [ -d $T/models/minimax-h3/transformer_ref ]" || fail "the lane folder, the adapter folder or transformer_ref on $BOX"
try "${RS[@]}" $S/job1716.sh $S/job1716f.sh $PV/drive1707.py $BOX:$Q/ || fail "scripts"
try "${RS[@]}" $PV/in/ref-a5.wav $PV/in/ref-a8.wav $BOX:$Q/in/ || fail "wavs"
try "${RS[@]}" $IN/first.jpg $IN/last.jpg $IN/prompt.txt $BOX:$Q/in/t1663/ || fail "pictures and prompt"
for k in 2714361fe8e8 2e1ce1686eb7; do
  if $SSH $BOX "[ -e $Q/tree-$k/COMMIT ]"; then say "tree $k already there"; continue; fi
  try "${RS[@]}" -z --delete --copy-dest=$T/t1707/tree-d9649bb06011 --copy-dest=$T/tree-2b2e9aef9905 --exclude='__pycache__' $S/tree-$k/ $BOX:$Q/tree-$k.part/ || fail "tree $k"
  try $SSH $BOX "mv $Q/tree-$k.part $Q/tree-$k" || fail "tree $k rename"
  say "tree there: $($SSH $BOX "cut -c1-12 $Q/tree-$k/COMMIT; sha256sum $Q/tree-$k/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py | cut -c1-12" | tr '\n' ' ')"
done
# The ref2v adapter (1.4 G): task 1707's staging copies it to the same place over the shared, slow lane. Wait for that
# copy while it runs; copy it here only if that staging ended without it, or after an hour.
AD=minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors; SRC=/home/smarton/models/lightx2v-h3-turbo/$AD
DST=$T/models/lightx2v-h3-turbo/$AD; F7=/home/smarton/fasth3/data/t1707/f201
WANT=$(grep -F "$AD" ${SRC%/*}/SHA256SUMS | head -n 1 | cut -d' ' -f1)
case $WANT in '' | *[!0-9a-f]*) WANT=$(nice -n 19 sha256sum $SRC | cut -d' ' -f1) ;; esac
n=0
until $SSH $BOX "[ -e $DST ]"; do
  if [ -e $F7/STAGE-FAILED ] || [ -e $F7/STAGED ] || [ $n -ge 60 ]; then
    say "copying the adapter here after $n min (task 1707's staging folder: $(ls $F7 | tr '\n' ' '))"
    try "${RS[@]}" $SRC $BOX:$DST.part1716 || fail "adapter copy"
    try $SSH $BOX "mv $DST.part1716 $DST" || fail "adapter rename"
    break
  fi
  n=$((n + 1)); sleep 60
done
GOT=$($SSH $BOX "nice -n 19 sha256sum $DST | cut -d' ' -f1")
[ "$GOT" = "$WANT" ] || fail "adapter sha256 on the box '$GOT' is not '$WANT'"
say "adapter there, sha256 equal (waited $n min)"
CHK=$($SSH $BOX "T1716_TREE=2e1ce1686eb7 bash $Q/job1716.sh holders 2>&1 | tail -n 3 | cut -c1-200; ls $Q | tr '\n' ' '")
say "box check: $CHK"
echo "$(TZ=America/Los_Angeles date '+%H:%M PST') trees 2714361fe8e8 and 2e1ce1686eb7" > $F/STAGED
say "STAGED"
