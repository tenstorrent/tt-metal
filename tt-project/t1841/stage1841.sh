#!/bin/bash
# stage1841.sh: build the stage of task 1841's rig on the project host (small files only; weights stay on the box).
set -euo pipefail
R=/home/smarton/fasth3/tt-metal/tt-project/t1841
D=/home/smarton/fasth3/data/flash-voice-authors
S1792=/home/smarton/fasth3/data/flash-authors-ref/stage/fasth3-t1792
S=$D/stage/fasth3-t1841
# stage1841.sh early: all but the text state (the box set-up can start); stage1841.sh: the text state too (SEED.sha256).
EARLY=${1:-}
[ "$EARLY" = early ] || [ -e $D/text-voice-s42/TEXT-DONE ] || { echo "no text state yet"; exit 1; }
mkdir -p $S/bin $S/in/voice $S/seed/voice
cp $R/job1841.sh $R/guard1841.sh $R/ref1841.py $R/chain1841.sh $R/up35-1841.sh $R/upc21-1841.sh $R/upd26-1841.sh $S/bin/
cp $R/../t1793/FILES.ref2va_bf16 $S/bin/  # sizes and sha256 of the weight files, for the fetch on yyz2-d35u02
cp $S1792/bin/requirements-ref.txt $S1792/bin/modular_model_index.json $S1792/bin/SHA256SUMS.h3-parts $S/bin/
cp /home/smarton/fasth3/data/flash/SHA256SUMS.ref2va_bf16 $S/bin/
mkdir -p $S/bin/wpy; cp /home/smarton/fasth3/data/flash/ref2va_bf16/*.py $S/bin/wpy/
(cd $D/in/voice && sha256sum first.png last.png prompt.txt voice.wav) > $S/bin/SHA256SUMS.in-voice
rsync -a --delete $S1792/src-flash/ $S/src-flash/; cp $S1792/src-flash.commit $S/
rsync -a $D/in/voice/ $S/in/voice/
rsync -a --delete $D/noise-voice-s42/ $S/noise-voice-s42/
if [ "$EARLY" != early ]; then
  cp $D/text-voice-s42/text-state.pt $D/text-voice-s42/text-state.json $S/seed/voice/
  (cd $S && sha256sum seed/voice/text-state.pt seed/voice/text-state.json) > $S/SEED.sha256
fi
if [ -e $D/text-voice-s42-e768/TEXT-DONE ]; then  # arm B: the picture reference at our port's size
  mkdir -p $S/seed/voice768; cp $D/text-voice-s42-e768/text-state.pt $D/text-voice-s42-e768/text-state.json $S/seed/voice768/
  (cd $S && sha256sum seed/voice768/text-state.pt seed/voice768/text-state.json) > $S/SEED-voice768.sha256
fi
(cd $S && find . -type f ! -name MANIFEST.sha256 ! -name 'SEED*.sha256' ! -name DEV.sha256 ! -path './seed/*' ! -path './dev/*' -print0 | sort -z | xargs -0 sha256sum) > $S/MANIFEST.sha256
echo "stage: $(grep -c . $S/MANIFEST.sha256) files, $(du -sh $S | cut -f1)"
