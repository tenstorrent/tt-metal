#!/bin/bash
# t512 host setup on blx01 (no device): release build of 73feec17564 (PR 60209 head 2981ef5d2a9 + t509 code commits
# 84538e83ee6, 73feec17564) from git-archive tars (head + submodules, made on g15blx02) under /var/tmp/fasth3/t512/pr.
# CPU-only, under ionice -c3 nice. Writes $D/setup.rc.
set -eo pipefail
F=/var/tmp/fasth3; D=$F/t512; W=$D/pr
trap 'echo $? > $D/setup.rc' EXIT
mkdir -p $D/tmp; rm -f $D/setup.rc
export HOME=$F/home XDG_CACHE_HOME=$F/home/.cache TMPDIR=$D/tmp CCACHE_DISABLE=1 CPM_SOURCE_CACHE=$F/.cpmcache
echo "[setup] start $(date -u '+%F %T') UTC df /: $(df -h / | tail -1)"
use=$(df --output=pcent / | tail -1 | tr -dc 0-9); [ "$use" -le 88 ] || { echo "df / $use% > 88%"; exit 5; }
if [ ! -e $W/ttnn/ttnn/_ttnn.so ]; then
  mkdir -p $W
  for f in head tracy tt-cluster-descriptors umd; do ionice -c3 nice -n 19 tar -x -f $D/$f.tar -C $W; done
  cd $W
  source $F/t460/python_env/bin/activate
  ionice -c3 nice -n 19 ./build_metal.sh --build-type Release
  find $W/build_Release -name '*.o' -delete
  deactivate
fi
test -e $W/ttnn/ttnn/_ttnn.so
echo 73feec175647b27a10818c4d8efd4b1212e9b092 > $W/COMMIT
echo "[setup] pr 73feec17564 $(du -sh $W | cut -f1)"
echo "[setup] done $(date -u '+%F %T') UTC df /: $(df -h / | tail -1)"
