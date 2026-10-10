#!/bin/bash
# t343 host setup on blx01 (no device): lean release builds of origin/main 14565689d1e (main arm) and the rebased
# #194 PR head 2981ef5d2a9 (pr arm) under /var/tmp/fasth3/t343/{main,pr}, one after the other.
# Writes $D/setup.rc when done (0 = ok). Run detached (setsid nohup).
set -eo pipefail
F=/var/tmp/fasth3; D=$F/t343; R=$F/t48
trap 'echo $? > $D/setup.rc' EXIT
mkdir -p $D; rm -f $D/setup.rc
echo "[setup] $(date -u '+%F %T') UTC df /: $(df -h / | tail -1)"
source $R/python_env/bin/activate
for arm in main pr; do
  case $arm in main) REF=14565689d1e;; pr) REF=2981ef5d2a9;; esac
  if [ ! -e $D/$arm/ttnn/ttnn/_ttnn.so ]; then
    [ -d $D/$arm ] || git -C $R worktree add -q --detach $D/$arm "$REF"
    cd $D/$arm
    [ "$(git rev-parse --short=11 HEAD)" = $REF ]
    git submodule update --init --recursive -q
    echo "[setup] build $arm $REF $(date -u '+%F %T') UTC"
    ./build_metal.sh --release > $D/build_$arm.log 2>&1
    echo "[setup] build $arm rc=$? $(date -u '+%F %T') UTC"
  fi
  test -e $D/$arm/ttnn/ttnn/_ttnn.so
  du -sh $D/$arm
done
echo "[setup] done $(date -u '+%F %T') UTC df /: $(df -h / | tail -1)"
