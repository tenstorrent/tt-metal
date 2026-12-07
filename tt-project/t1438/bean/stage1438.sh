#!/bin/bash
# task 1438: stages the CPU reference render for a Beanfield box (blx04 side). Small files only go over ssh (the route
# carries about 0.5 MB/s): the authors' HyperFlow repo the runner imports its helpers from, the runner, the job and
# status scripts, the package list, blx04's sha256 lists of the model parts and of the adapter, the prompt, both
# pictures, the device twin's start noise, the text conditioning made on blx04 and an unchanged copy of task 1432's
# measure (pulse1432.py). The box's folder must be new: /home/smarton/fasth3-ref1438.   stage1438.sh ALIAS
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1438; D=/home/smarton/fasth3/data/t1438
A=${1:?ssh alias}; S=$D/stage-bean/$A/fasth3-ref1438; SRC=/home/smarton/fasth3/data/t1124/src-gh-hyperflow/repo
T=/home/smarton/fasth3-ref1438; SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
PULSE=$E/pulse1432.py
[ -s "$D/ref-s44/text-state.pt" ] && [ -e "$D/prep.ok" ] || { echo "stage1438: the blx04 preparation (prep1438.sh) has not ended" >&2; exit 4; }
rm -rf "$D/stage-bean/$A"; mkdir -p "$S"/{bin,in,src-hyperflow,noise-s44,ref-s44}
rsync -a --exclude .git "$SRC" "$S/src-hyperflow/"
git -C "$SRC" rev-parse HEAD > "$S/src-hyperflow.commit"
cp "$E/ref1438.py" "$E/yuv1438.py" "$E/bean/job1438.sh" "$E/bean/status1438.sh" "$E/bean/SHA256SUMS.lightx2v" \
  "$R/tt-project/t1420/exabox/requirements-ref.txt" "$R/tt-project/t1420/bean/SHA256SUMS.h3-parts" \
  /home/smarton/models/minimax-h3/modular_model_index.json "$PULSE" "$S/bin/"
cp /home/smarton/fasth3/data/t1185/inputs/ex4-prompt.txt /home/smarton/fasth3/data/t1205/frames/ex4-first.png \
  /home/smarton/fasth3/data/t1205/frames/ex4-last.png "$S/in/"
cp "$D/noise-s44"/{condition,condition-last,video,audio}.pt "$D/noise-s44/noise.json" "$S/noise-s44/"
cp "$D/ref-s44/text-state.pt" "$S/ref-s44/"
(cd "$S" && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
$SSH "$A" "test ! -e $T/setup.ok && mkdir -p $T" < /dev/null || { echo "stage1438: $A not reached, or $T already set up" >&2; exit 2; }
for try in 1 2 3; do
  timeout 1500 rsync -a --partial -e "$SSH" "$S/" "$A:$T/" < /dev/null && break
  [ $try = 3 ] && { echo "stage1438: rsync to $A failed three times" >&2; exit 3; }
  sleep 20
done
$SSH "$A" "cd $T && sha256sum -c --quiet MANIFEST.sha256 && echo \"staged on \$(hostname): \$(wc -l < MANIFEST.sha256) files, commit \$(cat src-hyperflow.commit)\"" < /dev/null
