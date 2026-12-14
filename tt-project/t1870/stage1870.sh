#!/bin/bash
# stage1870.sh: build the stage of task 1870's constructed CPU reference on the project host (small files only,
# about 90 MB; the venv and the weights are task 1841's on the box). Needs prep1870.sh (inputs, noise) and
# text1870.sh (text state) done. Copies nothing to a box. From tt-project/t1841/stage1841.sh.
set -euo pipefail
R=/home/smarton/fasth3/tt-metal/tt-project/t1870
D=${D1870:-/home/smarton/fasth3/data/flash-fl-voice-cpu-ref}
S1792=/home/smarton/fasth3/data/flash-authors-ref/stage/fasth3-t1792
S=$D/stage/fasth3-t1870
[ -s $D/in/SHA256SUMS ] && [ -s $D/noise-s42/noise.json ] || { echo "no inputs or noise yet: run prep1870.sh"; exit 1; }
# PRE=1: stage everything but the text state (the box can run its set-up and the --dry check meanwhile)
[ -e $D/text-s42/TEXT-DONE ] || [ "${PRE:-0}" = 1 ] || { echo "no text state yet: run text1870.sh"; exit 1; }
(cd $D/in && sha256sum -c --quiet SHA256SUMS)
mkdir -p $S/bin/wpy $S/in $S/seed $S/noise-s42 $S/dev
cp $R/cpujob1870.sh $R/guard1870.sh $R/ref1870.py $R/upd26-1870.sh $R/cmp1870.py $S/bin/
cp $S1792/bin/modular_model_index.json $S1792/bin/SHA256SUMS.h3-parts $S/bin/
cp /home/smarton/fasth3/data/flash/SHA256SUMS.ref2va_bf16 $S/bin/
cp /home/smarton/fasth3/data/flash/ref2va_bf16/*.py $S/bin/wpy/
rsync -a --delete $S1792/src-flash/ $S/src-flash/; cp $S1792/src-flash.commit $S/
rsync -a --delete $D/in/ $S/in/
# the render reads condition.pt, condition2.pt, video.pt and audio.pt; the rows-*.pt copies stay on the project host
rsync -a --delete --exclude 'rows-*.pt' $D/noise-s42/ $S/noise-s42/
# the device job's meta.json (if it is here): the render checks its layout against it before the first forward
[ -s $D/dev-v6/meta.json ] && cp $D/dev-v6/meta.json $S/dev/meta.json
if [ -e $D/text-s42/TEXT-DONE ]; then
  cp $D/text-s42/text-state.pt $D/text-s42/text-state.json $S/seed/
  (cd $S && sha256sum seed/text-state.pt seed/text-state.json) > $S/SEED.sha256
fi
(cd $S && find . -type f ! -name MANIFEST.sha256 ! -name 'SEED*.sha256' ! -path './seed/*' -print0 | sort -z | xargs -0 sha256sum) > $S/MANIFEST.sha256
echo "stage $S: $(grep -c . $S/MANIFEST.sha256) files, $(du -sh $S | cut -f1); src-flash at $(head -c 12 $S/src-flash.commit)"
