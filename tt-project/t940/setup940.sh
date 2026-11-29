#!/bin/bash
# t940 one-time set-up (CPU only, no device; from t932's setup932.sh and t959's prep959.sh): the data folder, the
# converted-weights links, the tree snapshot and our own kernel cache.
#   setup940.sh [commit=COMMIT.t940]     a rerun changes nothing (T940_STEM: another file, e.g. v1nm025;
#                                        T940_LEAF: its converted leaf, linked instead of copied)
# Converted weights under $R/dit_cache/minimax-h3: the Mystic Full transformer is a reflink copy of sulphur's leaf
# (read in place, nothing written there; same btrfs, so no new blocks), the rest are links to the entries #772 used.
# Sulphur has no leaf yet (no worker loaded the file here): exit 4; then either wait for it or submit the first job
# with T940_CONVERT=1, which converts into our own folder.
# Code: $R/tree-<sha12> = a git archive of the commit with its COMMIT file. Binaries: #889's built landing worktree
# (worktrees/t889), whose ttnn and tt_metal must equal the commit's: nothing is built here.
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; D=$P/t940; R=/home/smarton/fasth3/data/t940; B=$P/worktrees/t889
SRC=/home/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3; A=/home/smarton/fasth3/data/t772/dit_cache/all/minimax-h3
ST=${T940_STEM:-v1nm}
F=$(bash $P/t997/where025.sh $ST) || { echo "no whole $ST.safetensors on this box (t997/where025.sh)"; exit 3; }
[ -r $F ] || { echo "no $F: Mystic Full is not staged on this box"; exit 3; }
sha=$(git -C $G rev-parse "${1:-$(cat $D/COMMIT.t940)}^{commit}"); W=$R/tree-${sha:0:12}
git -C $B diff --quiet $sha -- ttnn tt_metal || { echo "the commit's ttnn/tt_metal differ from the built tree $B"; exit 3; }
E=$R/dit_cache/minimax-h3; mkdir -p $E $R/tmp $R/out
if [ "$(cat $W/COMMIT 2>/dev/null)" != $sha ]; then
  rm -rf $W.new; mkdir $W.new
  git -C $G archive $sha models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
  echo $sha > $W.new/COMMIT; mv $W.new $W
fi
if [ ! -d $R/jit ]; then
  J=/home/smarton/fasth3/data/t959/jit; [ -d $J ] || J=/home/smarton/fasth3/data/t889/jit
  rm -rf $R/jit.new; nice -n 19 cp -a $J $R/jit.new; mv $R/jit.new $R/jit
fi
for c in text_encoder vae_decoder_t7_h16_w16_pxdenorm vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44 \
  audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 vision_tower; do
  mkdir -p $E/$c
  # t997: a link whose target is gone is taken out first (sulphur dropped leaves of its cache on 11-28 at 20:17 PST;
  # `ln -s` over such a link fails with File exists, and no job may write through one into /home/sulphur)
  for l in $E/$c/* $E/$c/.[!.]*; do if [ -L "$l" ] && [ ! -e "$l" ]; then rm -f "$l"; fi; done
  for v in $A/$c/*; do [ -d "$v" ] || continue; n=$(basename "$v"); [ -e $E/$c/$n ] || ln -s "$(readlink -f "$v")" $E/$c/$n; done
done
N=comfy_pruned_${ST}_$(stat -Lc %s $F)_resident_adaln; L=TP4_0_SP8_1_mesh4x8_bf16
if [ ! -r $E/$N/$L/cache_dict.json ]; then
  X=${T940_LEAF:-$SRC/$N/$L}
  [ -r $X/cache_dict.json ] || { echo "tree $W, kernel cache $R/jit; no converted Mystic Full weights at $X yet"; exit 4; }
  mkdir -p $E/$N; rm -rf $E/$N/$L.tmp
  if [ -n "${T940_LEAF:-}" ]; then  # t997's 0.25 file: links to the one converted copy on the box, never a second copy
    mkdir $E/$N/$L.tmp; for f in $X/*; do ln -s $f $E/$N/$L.tmp/; done
    rm $E/$N/$L.tmp/cache_dict.json; cp $X/cache_dict.json $E/$N/$L.tmp/
  else
    cp -r --reflink=always --no-preserve=mode,ownership $X $E/$N/$L.tmp
  fi
  [ "$(ls $E/$N/$L.tmp | wc -l)" = "$(ls $X | wc -l)" ] || { echo "copy of $N is short"; exit 3; }
  mv $E/$N/$L.tmp $E/$N/$L
fi
echo "weights $E/$N/$L ($(ls $E/$N/$L | wc -l) files); tree $W at $(cat $W/COMMIT); kernel cache $R/jit"
