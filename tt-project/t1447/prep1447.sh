#!/bin/bash
# prep1447.sh: stages /home/smarton/fasth3/data/t1447 for task 1447 (CPU only, no device). After t1419/prep1419.sh.
# Everything comes from task 1419's data folder as reflink copies (btrfs: no new space until a file is rewritten), so
# no job of this task writes under task 1419's folder: the python tree of the served commit, the weight caches
# (HyperFlow leaf, text encoder, VAE, audio decoder, vision tower), the kernel cache, the two pictures and cases.json.
set -euo pipefail
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t1447; Q=/home/smarton/fasth3/data/t1419
SHA=3170ed33b25739852fdc01e2ad2d18bf046d89a6  # the commit serving runs (task 1419's hfs, hfo and hfa arms)
mkdir -p $R/tmp $R/frames $R/out $R/jit
T=$R/tree-${SHA:0:12}
if [ ! -e $T/COMMIT ]; then
  rm -rf $T.new; mkdir -p $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
[ "$(cat $T/COMMIT)" = $SHA ] || { echo "prep1447: $T is not $SHA"; exit 3; }
# the tree must be the one task 1419 rendered seeds 42-44 from
diff -rq -x __pycache__ $Q/tree-${SHA:0:12} $T > $R/tmp/tree.diff 2>&1 || { echo "prep1447: tree differs from task 1419's: $(head -3 $R/tmp/tree.diff)"; exit 3; }
echo "tree $T: $(cat $T/COMMIT) (same files as task 1419's)"
if [ ! -e $R/dit_cache ]; then
  rm -rf $R/dit_cache.new; mkdir -p $R/dit_cache.new/minimax-h3
  E=$Q/dit_cache/minimax-h3
  for d in transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0 text_encoder vae_decoder_t7_h16_w16_pxdenorm \
    audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 vision_tower vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc; do
    cp -a --reflink=always $E/$d $R/dit_cache.new/minimax-h3/
  done
  find $R/dit_cache.new -name '*.lock' -delete
  mv $R/dit_cache.new $R/dit_cache
fi
[ -z "$(find $R/dit_cache -maxdepth 4 -xtype l | head -1)" ] || { echo "prep1447: broken link under $R/dit_cache"; exit 3; }
if [ ! -e $R/jit.copied ]; then
  cp -a --reflink=always $Q/jit/. $R/jit/
  echo "$(find $R/jit -type f | wc -l) files from $Q/jit" > $R/jit.copied
fi
for f in frames/ex4-first.png frames/ex4-last.png cases.json; do
  [ -e $R/$f ] || cp -a --reflink=always $Q/$f $R/$f
  cmp -s $Q/$f $R/$f || { echo "prep1447: $f differs from task 1419's"; exit 3; }
done
[ "$(sha256sum < $R/frames/ex4-first.png | cut -d' ' -f1)" = fa775f75695ceac3a41b5248808690089600e5eb3661428791af86c8fcee7ba9 ] || { echo "prep1447: the start picture is not the ex4 one"; exit 3; }
echo "prep1447 ok: $(ls $R | tr '\n' ' '); kernels: $(cat $R/jit.copied)"
