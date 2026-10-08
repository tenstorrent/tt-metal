#!/bin/bash
# t293 host setup on blx01 (no device): t48-tip Python tree and a lean origin/main build under /var/tmp/fasth3/t293.
# Usage: setup293.sh <t48_tip_sha> <main_sha>. Writes $D/setup.rc when done (0 = ok). Run detached (setsid nohup).
set -eo pipefail
F=/var/tmp/fasth3; D=$F/t293; T48=${1:?t48 sha}; MAIN=${2:?main sha}
trap 'echo $? > $D/setup.rc' EXIT
mkdir -p $D; rm -f $D/setup.rc
echo "[setup] $(date -u '+%F %T') UTC df /: $(df -h / | tail -1)"
R=$F/t48
git -C $R fetch -q origin ttp/t48-ltx25-integrated main
# Python tree for the best arm: t48 tip, models/ + pytest config only (C++ comes from the t48 build).
rm -rf $D/t48tree; mkdir -p $D/t48tree
git -C $R archive "$T48" models pytest.ini conftest.py | tar -x -C $D/t48tree
echo "$T48" > $D/t48tree/OVERLAY_COMMIT
# Main tree: a detached worktree of the t48 clone at origin/main, lean release build.
if [ ! -e $D/main/ttnn/ttnn/_ttnn.so ]; then
  [ -d $D/main ] || git -C $R worktree add -q --detach $D/main "$MAIN"
  cd $D/main
  git submodule update --init --recursive -q
  source $R/python_env/bin/activate
  ./build_metal.sh --release
fi
git -C $D/main rev-parse --short=11 HEAD
du -sh $D/main $D/t48tree
echo "[setup] done $(date -u '+%F %T') UTC df /: $(df -h / | tail -1)"
