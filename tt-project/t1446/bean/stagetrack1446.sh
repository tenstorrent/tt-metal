#!/bin/bash
# task 1446: stage the small files of one tracking-shot render (task 1445's shot from text, 124 frames) on a Beanfield
# box.  stagetrack1446.sh ALIAS TAG FOLDER   (TAG 44-124f-track or 44-124f-trackhalf; FOLDER on the box's raid)
# A box that already has setup.ok there (yyz2-b20u20) only gets the new files, checked with MANIFEST-<TAG>.sha256; a
# new folder gets MANIFEST.sha256, which job1446.sh checks before its set-up.
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1446; D=/home/smarton/fasth3/data/t1446
A=${1:?ssh alias}; TAG=${2:?tag}; T=${3:?folder on the box}; S=$D/stage-bean/$A-$TAG/fasth3-ref1446
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
[ -f "$D/text-s$TAG/TEXT-DONE" ] && [ -s "$D/text-s$TAG/text-state.pt" ] && [ -s "$D/noise-s$TAG/video.pt" ] && [ -s "$D/noise-s$TAG/audio.pt" ] && [ -s "$D/in/mo-prompt.txt" ] \
  || { echo "refused: the text state, the noise or the prompt of $TAG is not on blx04"; exit 1; }
rm -rf "$D/stage-bean/$A-$TAG"; mkdir -p "$S"/{bin,in,src-flash,noise-s$TAG,ref-s$TAG}
rsync -a --exclude .git "$D/src-gh-flash/repo" "$S/src-flash/"
git -C "$D/src-gh-flash/repo" rev-parse HEAD > "$S/src-flash.commit"
cp "$E/ref1446.py" "$E/bean/job1446.sh" "$E/bean/status1446.sh" "$E/bean/guard1446.sh" "$E/bean/requirements-ref.txt" "$E/bean/SHA256SUMS.h3-parts" \
   "$E/bean/SHA256SUMS.fl2va_bf16" /home/smarton/models/minimax-h3/modular_model_index.json "$S/bin/"
cp "$D/in/mo-prompt.txt" "$S/in/"
cp "$D/noise-s$TAG"/{video,audio}.pt "$D/noise-s$TAG/noise.json" "$S/noise-s$TAG/"
cp "$D/text-s$TAG/text-state.pt" "$S/ref-s$TAG/"
[ -f "$D/text-s$TAG/text-state.json" ] && cp "$D/text-s$TAG/text-state.json" "$S/ref-s$TAG/"
have=$($SSH "$A" "mkdir -p $T && { test -e $T/setup.ok && echo 1 || echo 0; }" < /dev/null)
MF=MANIFEST.sha256; [ "$have" = 1 ] && MF=MANIFEST-$TAG.sha256
(cd "$S" && find . -type f ! -name 'MANIFEST*' -print0 | sort -z | xargs -0 sha256sum > "$MF")
echo "stage: $(find "$S" -type f | wc -l) files, $(du -sh "$S" | cut -f1), manifest $MF (setup.ok on the box: $have)"
for try in 1 2 3; do
  timeout 1500 rsync -a --partial -e "$SSH" "$S/" "$A:$T/" < /dev/null && break
  [ $try = 3 ] && { echo "rsync to $A failed three times"; exit 1; }
  sleep 20
done
$SSH "$A" "cd $T && sha256sum -c --quiet $MF && echo \"staged on \$(hostname -s): $TAG, \$(du -sh . | cut -f1) in $T\"" < /dev/null
