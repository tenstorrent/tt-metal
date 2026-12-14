#!/bin/bash
# stage1841.sh: build the stage of task 1841's rig on the project host (small files only; weights stay on the box).
set -euo pipefail
R=/home/smarton/fasth3/tt-metal/tt-project/t1841
D=/home/smarton/fasth3/data/flash-voice-authors
S1792=/home/smarton/fasth3/data/flash-authors-ref/stage/fasth3-t1792
S=$D/stage/fasth3-t1841
[ -e $D/text-voice-s42/TEXT-DONE ] || { echo "no text state yet"; exit 1; }
mkdir -p $S/bin $S/in/voice $S/seed/voice
cp $R/job1841.sh $R/guard1841.sh $R/ref1841.py $S/bin/
cp $S1792/bin/requirements-ref.txt $S1792/bin/modular_model_index.json $S1792/bin/SHA256SUMS.h3-parts $S/bin/
cp /home/smarton/fasth3/data/flash/SHA256SUMS.ref2va_bf16 $S/bin/
(cd $D/in/voice && sha256sum first.png last.png prompt.txt voice.wav) > $S/bin/SHA256SUMS.in-voice
rsync -a --delete $S1792/src-flash/ $S/src-flash/; cp $S1792/src-flash.commit $S/
rsync -a $D/in/voice/ $S/in/voice/
rsync -a --delete $D/noise-voice-s42/ $S/noise-voice-s42/
cp $D/text-voice-s42/text-state.pt $D/text-voice-s42/text-state.json $S/seed/voice/
(cd $S && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum) > $S/MANIFEST.sha256
echo "stage: $(grep -c . $S/MANIFEST.sha256) files, $(du -sh $S | cut -f1)"
