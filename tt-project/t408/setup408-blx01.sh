#!/bin/bash
# t408 (CPU only, runs on blx01): tt-metal tree at ttp/t408-turbo-10s-6s-baseline, reusing the t284 Release
# build (the branch adds only Python on top of e24a2b93d79). Build outputs are hardlinked, not copied.
set -eo pipefail
F=/var/tmp/fasth3; A=$F/t48; S=$F/t284/b; B=$F/t408/b; REV=bff7d82040c
M=$F/t408/setup.marker
trap 'rc=$?; echo "rc=$rc step=${STEP:-?} $(date -u +%FT%TZ)" > $M' EXIT
export HOME=$F/home XDG_CACHE_HOME=$F/home/.cache TMPDIR=$F/tmp
set -x
STEP=fetch
git -C $A cat-file -e $REV^{commit} 2> /dev/null || git -C $A fetch -q $F/t408/t408.bundle ttp/t408-turbo-10s-6s-baseline
STEP=worktree
[ -d $B ] || git -C $A worktree add --detach $B $REV
cd $B
test "$(git rev-parse --short=11 HEAD)" = $REV
STEP=submodules
for p in tt_metal/third_party/tracy tt_metal/third_party/tt-cluster-descriptors tt_metal/third_party/umd; do
  git -c protocol.file.allow=always -c submodule.$p.url=$S/$p submodule update --init $p
done
STEP=artifacts
for d in build_Release generated runtime tt_metal/llrt/hal/generated tt_metal/pre-compiled; do
  [ -e $B/$d/.t408 ] && continue
  mkdir -p $B/$d && ionice -c3 nice -n 10 cp -al $S/$d/. $B/$d/ && touch $B/$d/.t408
done
ln -sfn build_Release build
cp -p $S/ttnn/ttnn/_ttnn.so ttnn/ttnn/_ttnn.so
STEP=verify
[ -z "$(git diff --name-only e24a2b93d79 HEAD | grep -vE '\.(py|md|sh|jpg|png)$')" ]
source $A/python_env/bin/activate
cd /tmp && TT_METAL_HOME=$B PYTHONPATH=$B:$B/ttnn python -c "import ttnn, os; print('ttnn from', os.path.dirname(ttnn.__file__))" | grep -q "$B/ttnn/ttnn"
grep -q MINIMAX_H3_TURBO_SAVE_DIR $B/models/tt_dit/tests/models/minimax_h3/test_pipeline_turbo_minimax_h3.py
echo SETUP408_DONE
STEP=done
