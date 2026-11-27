#!/bin/bash
# t778 (exabox login node, no device): stage the base tree, the python env and the cmake configure.
#   tree:   /data/smarton/fasth3/trees/t764tip = t764-sol-10eros-tip at f5a3c0431f34 (a git worktree of
#           /data/smarton/fasth3/t48, fed by t778.bundle: code moves by bundle, never by push)
#   env:    /data/smarton/fasth3/python_env (uv-managed python 3.10, blx04's package list freeze.txt)
#   cmake:  configure only (CPM downloads happen here, where there is internet); the compile runs in an sbatch job
# Resumable: each finished step leaves a marker in $T/src.steps. Ends with "SRC_RC=<rc>" in src.done.
set -o pipefail
F=/data/smarton/fasth3; T=$F/t778; REPO=$F/t48; NAME=t764tip; W=$F/trees/$NAME
SHA=f5a3c0431f34d25d940accc7888c3b645238a984
rm -f $T/src.done; mkdir -p $T/src.steps $F/trees
trap 'echo "SRC_RC=$? $(date -u +%FT%TZ)" > $T/src.done' EXIT
step() { [ -e $T/src.steps/$1 ] && { echo "[s778] $1: done before"; return 1; }; echo "[s778] $1 $(date -u +%T)"; return 0; }
ok() { touch $T/src.steps/$1; }
avail=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); echo "[s778] /data free ${avail}G"
[ "$avail" -ge 400 ] || { echo "[s778] /data too full"; exit 5; }

if step tree; then
  git -C $REPO fetch -q $T/t778.bundle "+refs/heads/t764-sol-10eros-tip:refs/fh/$NAME" || exit 3
  [ "$(git -C $REPO rev-parse refs/fh/$NAME)" = $SHA ] || { echo "[s778] bundle head is not $SHA"; exit 3; }
  [ -e $W/.git ] || git -C $REPO worktree add -q --detach $W $SHA || exit 3
  [ "$(git -C $W rev-parse HEAD)" = $SHA ] || { echo "[s778] tree not at $SHA"; exit 3; }
  ok tree
fi
if step submodules; then
  for n in tracy umd tt-cluster-descriptors; do
    git -C $W submodule update -q --init --depth 1 -- tt_metal/third_party/$n || { echo "[s778] submodule $n failed"; exit 4; }
  done
  git -C $W submodule status | sed 's/^/[s778]   /'
  ok submodules
fi
export UV_PYTHON_INSTALL_DIR=$F/uv-python UV_CACHE_DIR=$F/uv-cache
if step venv; then
  nice -n 19 uv venv -q --link-mode copy --managed-python --python 3.10 $F/python_env || exit 6
  ok venv
fi
if step packages; then
  grep -vE '^-e |^tt-metal|^ttnn==' $T/freeze.txt > $T/requirements.txt
  nice -n 19 uv pip install -q -p $F/python_env --link-mode copy --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match -r $T/requirements.txt || { echo "[s778] package install failed"; exit 6; }
  $F/python_env/bin/python -c 'import torch, numpy, pytest, loguru, safetensors, transformers, diffusers; print("[s778] torch", torch.__version__, "numpy", numpy.__version__)' || exit 6
  ok packages
fi
if step configure; then
  cd $W || exit 3
  export PATH=$F/python_env/bin:$PATH CCACHE_DIR=$F/ccache CCACHE_BASEDIR=$W
  nice -n 19 bash build_metal.sh --release --enable-ccache --cpm-source-cache $F/cpm-cache --configure-only > $T/configure.log 2>&1 \
    || { echo "[s778] configure failed:"; tail -30 $T/configure.log; exit 7; }
  tail -3 $T/configure.log
  ok configure
fi
echo "[s778] staged: tree $W at $(git -C $W rev-parse --short=12 HEAD), env $F/python_env, build dir configured"
