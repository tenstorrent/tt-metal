#!/bin/bash
# task 1420: stages the CPU reference render on exabox under /data/smarton/fasth3/t1420 (login node only, no compute node):
# the authors' code at its pinned commit, the runner, the package list, prompt, start picture, start noise and the text
# conditioning made on blx04. One rsync over the shared connection, then one remote call that links the model view and
# starts the venv build in the background (log venv-build.log, marker venv.rc).   stage1420.sh [SEED ...]
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1420; X=$R/tt-project/harness/bin/fasth3-exabox-conn
D=/home/smarton/fasth3/data/t1420; S=$D/stage-exabox/t1420; SRC=/home/smarton/fasth3/data/t1124/src-gh-hyperflow/repo
SEEDS=${*:-44}
rm -rf "$D/stage-exabox"; mkdir -p "$S"/{bin,in,src-hyperflow}
rsync -a --exclude .git "$SRC" "$S/src-hyperflow/"
git -C "$SRC" rev-parse HEAD > "$S/src-hyperflow.commit"
cp "$E/ref1420.py" "$E/exabox/render-job.sh" "$E/exabox/precheck-job.sh" "$E/exabox/requirements-ref.txt" "$S/bin/"
cp /home/smarton/models/minimax-h3/SHA256SUMS "$S/bin/SHA256SUMS.h3"
cp /home/smarton/models/minimax-h3/modular_model_index.json "$S/bin/"
cp /home/smarton/fasth3/data/t1185/inputs/ex4-prompt.txt /home/smarton/fasth3/data/t1185/inputs/ex4-first.png "$S/in/"
for s in $SEEDS; do
  mkdir -p "$S/noise-s$s" "$S/ref-s$s"; cp "$D/noise-s$s"/* "$S/noise-s$s/"
  [ ! -f "$D/ref-s$s/text-state.pt" ] || cp "$D/ref-s$s/text-state.pt" "$S/ref-s$s/"
done
(cd "$S" && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
timeout 1500 "$R/tt-project/harness/bin/ttp" lock exabox -- rsync -a --partial -e "ssh $("$X" opts)" "$S" exabox-login:/data/smarton/fasth3/
timeout 600 "$R/tt-project/harness/bin/ttp" lock exabox -- "$X" ssh 'bash -s' <<'REMOTE'
set -e
F=/data/smarton/fasth3; T=$F/t1420
cd $T && sha256sum -c --quiet MANIFEST.sha256 && echo "manifest ok: $(wc -l < MANIFEST.sha256) files, commit $(cat src-hyperflow.commit)"
mkdir -p $T/model $T/home $T/run $T/jobs
for c in audio_scheduler audio_vae processor scheduler tokenizer transformer vae model_index.json; do
  [ -e $F/models/minimax-h3/$c ] && ln -sfn $F/models/minimax-h3/$c $T/model/$c || echo "MISSING on exabox: models/minimax-h3/$c"
done
cp $T/bin/modular_model_index.json $T/model/
ls -l $F/models/lightx2v-h3-turbo/ | cut -c1-160
if [ ! -x $T/venv/bin/python ] && [ ! -e $T/venv-build.pid ]; then
  export UV_CACHE_DIR=$F/uv-cache UV_PYTHON_INSTALL_DIR=$F/uv-python
  PY=$(ls $F/uv-python/cpython-3.10.*-linux-x86_64-gnu/bin/python3.10 | tail -1)
  nohup sh -c "nice -n 19 uv venv --python $PY $T/venv && nice -n 19 uv pip install --python $T/venv/bin/python --no-deps \
    --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu -r $T/bin/requirements-ref.txt; \
    echo \$? > $T/venv.rc" > $T/venv-build.log 2>&1 < /dev/null &
  echo $! > $T/venv-build.pid; echo "venv build started with $PY (pid $!)"
else
  echo "venv: $(cat $T/venv.rc 2> /dev/null || echo building)"
fi
sha256sum $F/bin/fh-submit.sh | cut -c1-16
sinfo -h -N -n bh-glx-120-a07u02,bh-glx-120-a07u08,bh-glx-110-a08u14 -o '%N %T %P %E' | sort -u
REMOTE
