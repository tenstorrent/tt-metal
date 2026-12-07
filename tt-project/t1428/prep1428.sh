#!/bin/bash
# prep1428.sh: stages task 1428's data folder (CPU only, through harness/bin/fasth3-cpu). Safe to rerun.
#   tree-<12>  a copy of an ltx-rt commit's python tree (git archive), one per commit named
#   dit_cache  weight leaves of ltx-rt (reflink copy of task 1205's: HyperFlow, LightX2V v1.3, base H3, encoders, VAE)
#   jit        kernel cache of the t1140-land build (reflink copy of task 1409's, the newest)
#   frames, cases.json  the ex4 hedgehog start picture and the request text (task 1321's copies)
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t1428
mkdir -p $R/tmp $R/frames $R/out $R/jit
for SHA in "$@"; do
  SHA=$(git -C $G rev-parse "$SHA^{commit}"); T=$R/tree-${SHA:0:12}
  if [ "$(cat $T/COMMIT 2>/dev/null)" != "$SHA" ]; then
    rm -rf $T.new; mkdir -p $T.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
    echo $SHA > $T.new/COMMIT; rm -rf $T; mv $T.new $T
  fi
  echo "tree $T: $(cat $T/COMMIT)"
done
if [ ! -d $R/dit_cache ]; then
  rm -rf $R/dit_cache.new
  cp -a --reflink=auto /home/smarton/fasth3/data/t1205/dit_cache $R/dit_cache.new
  find $R/dit_cache.new -name '*.lock' -delete
  mv $R/dit_cache.new $R/dit_cache
fi
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "broken link under $R/dit_cache"; exit 3; }
if [ ! -e $R/jit.copied ]; then
  cp -a --reflink=auto /home/smarton/fasth3/data/t1409/jit/. $R/jit/ && echo "from data/t1409/jit $(date -u +%FT%TZ)" > $R/jit.copied
fi
Q=/home/smarton/fasth3/data/t1321
for f in frames/ex4-first.png frames/ex4-last.png cases.json; do
  [ -e $R/$f ] || cp -a --reflink=auto $Q/$f $R/$f
  cmp -s $Q/$f $R/$f || { echo "$f differs from task 1321's"; exit 3; }
done
[ "$(sha256sum < $R/frames/ex4-first.png | cut -c1-64)" = fa775f75695ceac3a41b5248808690089600e5eb3661428791af86c8fcee7ba9 ] || { echo "ex4 start picture: wrong sha256"; exit 3; }
echo "prep1428 ok: $(ls $R | tr '\n' ' ')"
