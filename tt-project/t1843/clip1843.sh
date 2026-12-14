#!/bin/bash
# task 1843: the clip of the authors' bf16 control against the authors' fp32 clip (text, seed 42, 6 forwards).
# Run here (blx04) once the control on yyz2-d30u08 has ended (cmp/OK-refend). CPU only, no device, no render.
#   tt-project/t1843/clip1843.sh        exit 0: rows written; 75: the control has not ended or left no clip
# Writes $D/rows/clip-bf16-vs-fp32{,.txt} and copies the watcher's end table to $D/cmp/.
set -u
B=yyz2-d30u08; Q=/mnt/raid/smarton/fasth3-t1843
R=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data/flash-drift/t1843
REF=/home/smarton/fasth3/data/flash-authors-ref/ref-text-s42/authors-export.mp4
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
S="ssh -o BatchMode=yes -o ConnectTimeout=12"
timeout 30 $S $B "test -e $Q/cmp/OK-refend" || { echo "clip1843: the control has not ended (no cmp/OK-refend)"; exit 75; }
mkdir -p $D/ref-text-s42-bf16 $D/cmp $D/rows
timeout 120 rsync -a -e "$S" $B:$Q/cmp/ref-bf16-vs-fp32-end.txt $D/cmp/ || echo "clip1843: no end table copied"
timeout 300 rsync -a -e "$S" --include='*.mp4' --include='run.log' --include='progress.jsonl' --exclude='*' \
  $B:$Q/ref-text-s42-bf16/ $D/ref-text-s42-bf16/ || { echo "clip1843: copy from $B failed"; exit 1; }
clip=
for n in authors-export.mp4 flash.mp4; do [ -s $D/ref-text-s42-bf16/$n ] && { clip=$D/ref-text-s42-bf16/$n; break; }; done
[ -n "$clip" ] || { echo "clip1843: the control left no clip: $(tail -3 $D/ref-text-s42-bf16/run.log | cut -c1-300)"; exit 75; }
$R/tt-project/harness/bin/fasth3-cpu $PY -I $R/tt-project/t1792/clipcmp1792.py --ref $REF --ours $clip \
  --label "authors bf16 vs fp32, text s42" --out $D/rows/clip-bf16-vs-fp32 > $D/rows/clip-bf16-vs-fp32.txt 2>&1 \
  || { echo "clip1843: clipcmp1792.py failed (see $D/rows/clip-bf16-vs-fp32.txt)"; exit 1; }
grep -E "^FINAL|flicker" $D/rows/clip-bf16-vs-fp32.txt | cut -c1-500
echo "ours against the same fp32 clip (task 1792):"
grep -h -E "^FINAL" /home/smarton/fasth3/data/flash-authors-ref/rows/text-clip-*.txt | cut -c1-500
