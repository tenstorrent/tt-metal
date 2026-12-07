#!/bin/bash
# task 1446: stage the small files of the HyperFlow Flash CPU reference for one seed on a Beanfield box (the big model
# files are fetched there without a token and checked against blx04's sha256 lists by job1446.sh).
# stage1446.sh ALIAS SEED [FOLDER]    Files go only under FOLDER on the box (default /home/smarton/fasth3-ref1446;
# /mnt/raid/smarton/fasth3-ref1446 where the box has the raid, user message id 3804).
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1446; D=/home/smarton/fasth3/data/t1446; N=/home/smarton/fasth3/data/t1420
A=${1:?ssh alias}; SEED=${2:?seed}; S=$D/stage-bean/$A/fasth3-ref1446; T=${3:-/home/smarton/fasth3-ref1446}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
rm -rf "$D/stage-bean/$A"; mkdir -p "$S"/{bin,in,src-flash,noise-s$SEED,ref-s$SEED}
rsync -a --exclude .git "$D/src-gh-flash/repo" "$S/src-flash/"
git -C "$D/src-gh-flash/repo" rev-parse HEAD > "$S/src-flash.commit"
cp "$E/ref1446.py" "$E/bean/job1446.sh" "$E/bean/status1446.sh" "$E/bean/guard1446.sh" "$E/bean/requirements-ref.txt" "$E/bean/SHA256SUMS.h3-parts" \
   "$E/bean/SHA256SUMS.fl2va_bf16" /home/smarton/models/minimax-h3/modular_model_index.json "$S/bin/"
cp /home/smarton/fasth3/data/t1185/inputs/ex4-prompt.txt /home/smarton/fasth3/data/t1185/inputs/ex4-first.png "$S/in/"
cp "$N/noise-s$SEED"/{condition,video,audio}.pt "$N/noise-s$SEED/noise.json" "$S/noise-s$SEED/"
cp "$N/ref-s44/text-state.pt" "$S/ref-s$SEED/"
(cd "$S" && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
echo "stage: $(find "$S" -type f | wc -l) files, $(du -sh "$S" | cut -f1)"
$SSH "$A" "test ! -e $T/setup.ok && mkdir -p $T" < /dev/null || { echo "refused: $A already has $T/setup.ok (or ssh failed)"; exit 1; }
for try in 1 2 3; do
  timeout 1500 rsync -a --partial -e "$SSH" "$S/" "$A:$T/" < /dev/null && break
  [ $try = 3 ] && { echo "rsync to $A failed three times"; exit 1; }
  sleep 20
done
$SSH "$A" "cd $T && sha256sum -c --quiet MANIFEST.sha256 && echo \"staged on \$(hostname -s): \$(find . -type f | wc -l) files, \$(du -sh . | cut -f1)\"" < /dev/null
