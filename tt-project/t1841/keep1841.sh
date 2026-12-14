#!/bin/bash
# keep1841.sh: on the project host, copy what the forward-1 compare of task 1841 used from yyz2-d30u08 before the
# clean-up there: the authors' forward-1 dump and noise (arm B), and the sound rows, start rows and meta of our
# port's device dump (the video rows of the dump stay on the box: 28 MB a file).
set -uo pipefail
T=yyz2-d30u08:/mnt/raid/smarton/fasth3-t1841; D=/home/smarton/fasth3/data/flash-voice-authors/f1
cd /home/smarton/fasth3/tt-metal/tt-project
ttp copy -- rsync -a --timeout=300 --include='forward00.pt' --include='noise-*.pt' --include='run.log' --include='*.json' \
  --include='*.jsonl' --exclude='*' $T/ref-voice768-s42/ $D/ref-voice768-s42/ || exit 3
ttp copy -- rsync -a --timeout=300 --include='*/' --include='*xa*' --include='*va*' --include='start-*' --include='final-*' \
  --include='meta.json' --exclude='*' $T/dev/out/a2-s42/ $D/dev-a2-s42/ || exit 3
echo "keep1841: $(du -sh $D | cut -f1) in $D: $(ls $D/ref-voice768-s42 | wc -l) + $(ls $D/dev-a2-s42 | wc -l) files"
