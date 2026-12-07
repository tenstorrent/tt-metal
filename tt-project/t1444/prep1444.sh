#!/bin/bash
# prep1444.sh: stages task 1444's data folder (CPU only, through harness/bin/fasth3-cpu). Safe to rerun.
#   tree-<12>  a copy of a commit's python tree (git archive), one per commit named
#   dit_cache  weight leaves of ltx-rt: task 1429's (links into serving's leaves, read only: text encoder, sound
#              decoder, 8-step HyperFlow; VAE leaves by reflink) and the Flash transformer leaf, a reflink copy of the
#              one task 1445's arm A converted from the same files (blx04 jobs 623 and 632: same tensor names, shapes
#              and mesh mapping as ltx-rt writes; the device rows of step 5 check it against arm A)
#   jit        kernel cache of the t1140-land build (reflink copy of task 1429's)
#   frames, cases.json  the hedgehog ex4 pictures, the tracking-shot pictures and the request texts (task 1429's)
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t1444; Q=/home/smarton/fasth3/data/t1429
F=/home/smarton/fasth3/data/flash/fl2va_bf16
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
E=$R/dit_cache/minimax-h3
if [ ! -d $E ]; then
  rm -rf $R/dit_cache.new; mkdir -p $R/dit_cache.new
  cp -a --reflink=auto $Q/dit_cache/minimax-h3 $R/dit_cache.new/minimax-h3
  find $R/dit_cache.new -name '*.lock' -delete
  mv $R/dit_cache.new $R/dit_cache
fi
# the Flash leaf: named as MiniMaxH3FlashPipeline._dit_weight_mode names it (sha256 of config.json + the index json)
DIG=$(cat $F/config.json $F/diffusion_pytorch_model.safetensors.index.json | sha256sum | cut -c1-12)
NAME=transformer_resident_adaln_flash_fl2va_bf16_$DIG/TP4_0_SP8_1_mesh4x8_bf16
A=/home/smarton/fasth3/data/t1445/dit_cache-a/minimax-h3/$NAME
if [ ! -e $E/$NAME/cache_dict.json ]; then
  [ -e $A/cache_dict.json ] || { echo "no complete Flash leaf of task 1445 at $A"; exit 3; }
  n=$(find $A -maxdepth 1 -name '*.tensorbin' | wc -l); [ "$n" = 504 ] || { echo "$A: $n tensors, not 504"; exit 3; }
  rm -rf $E/$NAME.new; mkdir -p $(dirname $E/$NAME)
  cp -a --reflink=always $A $E/$NAME.new
  printf '{"format": 1, "source": "reflink copy of task 1445 arm A leaf (blx04 jobs 623, 632)"}\n' > $E/$NAME.new/cache_dict.json
  mv $E/$NAME.new $E/$NAME
fi
echo "flash leaf $E/$NAME: $(find $E/$NAME -maxdepth 1 -name '*.tensorbin' | wc -l) tensors"
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "broken link under $R/dit_cache"; exit 3; }
if [ ! -e $R/jit.copied ]; then
  cp -a --reflink=always $Q/jit/. $R/jit/ && echo "from data/t1429/jit $(date -u +%FT%TZ)" > $R/jit.copied
fi
for f in frames/ex4-first.png frames/ex4-last.png frames/mo-first.png frames/mo-last.png cases.json; do
  [ -e $R/$f ] || cp -a --reflink=auto $Q/$f $R/$f
  cmp -s $Q/$f $R/$f || { echo "$f differs from task 1429's"; exit 3; }
done
[ "$(sha256sum < $R/frames/ex4-first.png | cut -c1-64)" = fa775f75695ceac3a41b5248808690089600e5eb3661428791af86c8fcee7ba9 ] || { echo "ex4 start picture: wrong sha256"; exit 3; }
echo "prep1444 ok: $(ls $R | tr '\n' ' ')"
