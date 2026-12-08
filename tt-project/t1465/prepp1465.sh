#!/bin/bash
# prepp1465.sh <commit>...: stages task 1465's folder for the ltx-rt port arm S, CPU only. Safe to rerun. From
# t1445/prepp1445.sh; nothing is written outside data/t1465, task 1445's folder is only read.
#   port/tree-<12>  a copy of a commit's python tree (git archive), one per commit named
#   port/dit_cache  reflink copy of task 1445's weight leaves (port/dit_cache)
#   port/jit        reflink copy of task 1445's kernel cache of its port build (port/build, read in place by runp1465.sh)
# The pictures and request texts are task 1445's own files, read in place (frames/, cases.json).
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t1465; Q=/home/smarton/fasth3/data/t1445
F=/home/smarton/fasth3/data/flash/fl2va_bf16
mkdir -p $R/port $R/tmp
for SHA in "$@"; do
  SHA=$(git -C $G rev-parse "$SHA^{commit}"); T=$R/port/tree-${SHA:0:12}
  if [ "$(cat $T/COMMIT 2>/dev/null)" != "$SHA" ]; then
    rm -rf $T.new; mkdir -p $T.new
    git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
    echo $SHA > $T.new/COMMIT; rm -rf $T; mv $T.new $T
  fi
  echo "tree $T: $(cat $T/COMMIT)"
done
E=$R/port/dit_cache/minimax-h3
if [ ! -d $E ]; then
  rm -rf $R/port/dit_cache.new; mkdir -p $R/port/dit_cache.new
  cp -a --reflink=always $Q/port/dit_cache/minimax-h3 $R/port/dit_cache.new/minimax-h3
  find $R/port/dit_cache.new -name '*.lock' -delete
  mv $R/port/dit_cache.new $R/port/dit_cache
fi
DIG=$(cat $F/config.json $F/diffusion_pytorch_model.safetensors.index.json | sha256sum | cut -c1-12)
NAME=transformer_resident_adaln_flash_fl2va_bf16_$DIG/TP4_0_SP8_1_mesh4x8_bf16
n=$(find $E/$NAME -maxdepth 1 -name '*.tensorbin' | wc -l); [ "$n" = 504 ] || { echo "$E/$NAME: $n tensors, not 504"; exit 3; }
[ -e $E/$NAME/cache_dict.json ] || { echo "no cache_dict.json in $E/$NAME"; exit 3; }
[ -z "$(find $R/port/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "broken link under $R/port/dit_cache"; exit 3; }
if [ ! -e $R/port/jit.copied ]; then
  rm -rf $R/port/jit.new; mkdir -p $R/port/jit.new
  cp -a --reflink=always $Q/port/jit/. $R/port/jit.new/ && mv $R/port/jit.new $R/port/jit && echo "from data/t1445/port/jit $(date -u +%FT%TZ)" > $R/port/jit.copied
fi
for f in frames/ex4-first.png frames/ex4-last.png cases.json; do
  [ -s $Q/$f ] || { echo "task 1445's $f is missing"; exit 3; }
done
[ "$(sha256sum < $Q/frames/ex4-first.png | cut -c1-64)" = fa775f75695ceac3a41b5248808690089600e5eb3661428791af86c8fcee7ba9 ] || { echo "ex4 start picture: wrong sha256"; exit 3; }
echo "prepp1465 ok: $(ls $R/port | tr '\n' ' ')"
