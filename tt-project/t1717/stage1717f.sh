#!/bin/bash
# stage1717f.sh [dry]: task 1717's files for the cut-3 pair on f201 (guest box), CPU and disk only, nothing on the device:
# the two Python-only trees (before 2e1ce1686eb7, after 347da6f53d63) hard-linked against task 1707's tree on the box
# (rsync -c --link-dest: only files that differ cross the shared queue), the job body, the pair wrapper, the driver and
# the 6.5 s soundtrack (0.8 MB). dry: only says how many bytes would cross. Ends with STAGED or STAGE-FAILED.
set -uo pipefail
BOX=f201; T=/home/smarton/fasth3-f201; Q=$T/t1717; D=/home/smarton/fasth3/data/t1717; S=$D/job; F=$D/c3f
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
RS=(nice -n 19 ionice -c3 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
A65=/home/smarton/fasth3/private/audio-ref/t1717/in/ref-a65.wav
DRY=; [ "${1:-}" = dry ] && DRY=-n
mkdir -p $F
fail() { echo "STAGE-FAILED $*"; exit 1; }
( cd $D/tree-2e1ce1686eb7 && find . -type f -not -path '*/__pycache__/*' | sed 's|^\./||' | sort ) > $F/files.lst
[ "$(wc -l < $F/files.lst)" -gt 1000 ] || fail "the file list of tree-2e1ce1686eb7 is too short"
for f in COMMIT conftest.py pytest.ini models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py; do
  for k in 2e1ce1686eb7 347da6f53d63; do [ -s $D/tree-$k/$f ] || fail "no $f in the local tree-$k"; done
done
$SSH $BOX "mkdir -p $Q/in $Q/res && test -s $T/t1707/tree-d9649bb06011/COMMIT" || fail "no route, or task 1707's tree is not on the box"
for k in 2e1ce1686eb7 347da6f53d63; do
  if [ -z "$DRY" ] && $SSH $BOX "test -s $Q/tree-$k/COMMIT"; then echo "tree-$k: already on the box"; continue; fi
  LD=(--link-dest=$T/t1707/tree-d9649bb06011); [ $k = 347da6f53d63 ] && LD+=(--link-dest=$Q/tree-2e1ce1686eb7)
  "${RS[@]}" $DRY -c -z --stats --files-from=$F/files.lst "${LD[@]}" $D/tree-$k/ $BOX:$Q/tree-$k.part/ > $F/stage-$k${DRY:+-dry}.log 2>&1 \
    || fail "rsync of tree-$k: $(tail -n 2 $F/stage-$k${DRY:+-dry}.log | tr '\n' ' ' | cut -c1-300)"
  echo "tree-$k${DRY:+ (dry)}: $(grep -aE 'Number of regular files transferred|Total transferred file size' $F/stage-$k${DRY:+-dry}.log | tr '\n' ' ')"
  [ -n "$DRY" ] || $SSH $BOX "mv $Q/tree-$k.part $Q/tree-$k" || fail "rename of tree-$k"
done
[ -n "$DRY" ] && { echo "DRY-DONE"; exit 0; }
"${RS[@]}" $S/job1717.sh $S/job1717f.sh $S/drive1717.py $BOX:$Q/ && "${RS[@]}" $A65 $BOX:$Q/in/ || fail "rsync of the scripts or ref-a65.wav"
for k in 2e1ce1686eb7 347da6f53d63; do
  l=$(sha256sum < $D/tree-$k/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py | cut -c1-16)
  r=$($SSH $BOX "sha256sum < $Q/tree-$k/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py | cut -c1-16; find $Q/tree-$k -type f | wc -l; cut -c1-12 $Q/tree-$k/COMMIT") || fail "read of tree-$k on the box"
  [ "$(echo "$r" | sed -n 1p)" = "$l" ] || fail "tree-$k: the pipeline file differs on the box"
  [ "$(echo "$r" | sed -n 3p)" = "$k" ] || fail "tree-$k: COMMIT on the box reads $(echo "$r" | sed -n 3p)"
  echo "tree-$k on the box: pipeline sha256 $l, $(echo "$r" | sed -n 2p) files (the list has $(wc -l < $F/files.lst))"
done
r=$($SSH $BOX "grep -c '^# READY1707' $Q/drive1717.py; sha256sum < $Q/in/ref-a65.wav | cut -c1-16; bash -n $Q/job1717.sh && bash -n $Q/job1717f.sh && echo SYNTAX-OK; du -sh --apparent-size $Q | cut -f1") || fail "read of the scripts on the box"
echo "$r" | tr '\n' ' '; echo
echo "$r" | grep -q SYNTAX-OK && [ "$(echo "$r" | sed -n 2p)" = "$(sha256sum < $A65 | cut -c1-16)" ] || fail "scripts or ref-a65.wav differ on the box"
echo "$(TZ=America/Los_Angeles date '+%H:%M PST') tree-2e1ce1686eb7, tree-347da6f53d63, job1717.sh, job1717f.sh, drive1717.py, in/ref-a65.wav" > $F/STAGED
echo STAGED
