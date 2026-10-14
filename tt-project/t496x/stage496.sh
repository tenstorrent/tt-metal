#!/bin/bash
# t496 (exabox-login, no device): check out the push head 762cb541151 at /data/smarton/fasth3/t496/src as a worktree
# of the t48 repo there, from t496.bundle; install graphviz (missing from python_env) into t496/pydeps. Marker stage496.done.
set -eo pipefail
F=/data/smarton/fasth3; T=$F/t496; W=$T/src; REV=762cb5411515c172d282811a4dac58df38cafe00
trap 'echo "STAGE496_RC=$?" > $T/stage496.done' EXIT
rm -f $T/stage496.done
cd $F/t48
git fetch $T/t496.bundle "+refs/heads/t496-push:refs/remotes/t496/push"
[ -e $W/.git ] || git worktree add --detach $W $REV
cd $W; git checkout --detach $REV
for n in tracy umd tt-cluster-descriptors; do git submodule update --init --depth 1 -- tt_metal/third_party/$n; done
[ -d $T/pydeps/graphviz ] || uv pip install -q --no-deps --python $F/python_env/bin/python --target $T/pydeps graphviz==0.21
echo "[s496] source at $(git rev-parse HEAD)"
