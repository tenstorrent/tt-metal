#!/bin/bash
# task 1420: stages one seed's CPU reference render for a Beanfield box (blx04 side). Small files only go over ssh (the
# route carries about 0.5 MB/s): the authors' code at its pinned commit, the runner, the job script, the package list,
# blx04's sha256 lists of the model parts, prompt, start picture, the seed's start noise, the text conditioning made on
# blx04 and, where blx04 has it, the seed's first forward (replayed if the box's input equals blx04's bit for bit).
# The box's folder must be new: /home/smarton/fasth3-ref1420.   stage1420.sh ALIAS SEED
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1420; D=/home/smarton/fasth3/data/t1420
A=${1:?ssh alias}; SEED=${2:?seed}; S=$D/stage-bean/$A/fasth3-ref1420; SRC=/home/smarton/fasth3/data/t1124/src-gh-hyperflow/repo
T=/home/smarton/fasth3-ref1420; SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
rm -rf "$D/stage-bean/$A"; mkdir -p "$S"/{bin,in,src-hyperflow,noise-s$SEED,ref-s$SEED}
rsync -a --exclude .git "$SRC" "$S/src-hyperflow/"
git -C "$SRC" rev-parse HEAD > "$S/src-hyperflow.commit"
cp "$E/ref1420.py" "$E/bean/job1420.sh" "$E/exabox/requirements-ref.txt" "$E/bean/SHA256SUMS.h3-parts" "$E/bean/SHA256SUMS.lora" \
  /home/smarton/models/minimax-h3/modular_model_index.json "$S/bin/"
sed "s#^T=/data/smarton/fasth3/t1420;#T=$T;#" "$E/exabox/status1420.sh" > "$S/bin/status1420.sh"
grep -q "^T=$T;" "$S/bin/status1420.sh"
cp /home/smarton/fasth3/data/t1185/inputs/ex4-prompt.txt /home/smarton/fasth3/data/t1185/inputs/ex4-first.png "$S/in/"
cp "$D/noise-s$SEED"/{condition,video,audio}.pt "$D/noise-s$SEED/noise.json" "$S/noise-s$SEED/"
cp "$D/ref-s44/text-state.pt" "$S/ref-s$SEED/"
[ ! -f "$D/ref-s$SEED/forward00.pt" ] || cp "$D/ref-s$SEED/forward00.pt" "$S/ref-s$SEED/"
(cd "$S" && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
$SSH "$A" "test ! -e $T/setup.ok && mkdir -p $T" < /dev/null || { echo "stage1420: $A not reached, or $T already set up" >&2; exit 2; }
for try in 1 2 3; do
  timeout 1500 rsync -a --partial -e "$SSH" "$S/" "$A:$T/" < /dev/null && break
  [ $try = 3 ] && { echo "stage1420: rsync to $A failed three times" >&2; exit 3; }
  sleep 20
done
$SSH "$A" "cd $T && sha256sum -c --quiet MANIFEST.sha256 && echo \"staged on \$(hostname): \$(wc -l < MANIFEST.sha256) files, seed $SEED, commit \$(cat src-hyperflow.commit)\"" < /dev/null
