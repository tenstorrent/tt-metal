#!/bin/bash
# t1112 prep (CPU only, no device): what the arms' device jobs read, all under the task's own data folder.
#   prep1112.sh <commit> [cand]
# - tree-<commit>: `git archive` of the ltx-rt commit the sweep task (1109) renders on.
# - cache-attn, cache-mlp (and cache-cand with `cand`): a device weights cache folder per arm. The other components'
#   converted leaves are links to task 1106's (read only there); NO transformer leaf, so the job converts its own
#   device weights from its own pick and no other file's converted weights can serve it.
# - jit: a reflink copy of task 1106's kernel cache. in/: the sweep task's start frame and prompts (copies, sha256 kept).
# A finished part is skipped. Ends with the marker `ready` (its time starts the 30 minutes of run1112.sh's wait).
set -euo pipefail
SHA=${1:?commit}; WITH=${2:-}
G=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t1112
S=/home/smarton/fasth3/data/t1106/dit_cache/minimax-h3; J=/home/smarton/fasth3/data/t1106/jit; I=/home/smarton/fasth3/data/t1109
mkdir -p $R/tmp $R/out $R/in
T=$R/tree-${SHA:0:12}
if [ ! -s $T/COMMIT ]; then
  rm -rf $T.new; mkdir $T.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $T.new
  echo $SHA > $T.new/COMMIT; mv $T.new $T
fi
leaf() {  # leaf <cache folder> <component> <leaf name>: a folder of ours holding a link to the converted leaf
  local src; src=$(readlink -f $S/$2/$3)  # the audio decoder's cache_dict.json is empty: -e, as the sweep task's prep
  [ -e $src/cache_dict.json ] || { echo "T1112_PREP missing $S/$2/$3"; exit 3; }
  mkdir -p $1/minimax-h3/$2
  [ -e $1/minimax-h3/$2/$3 ] || ln -s $src $1/minimax-h3/$2/$3
}
for arm in attn mlp $WITH; do
  C=$R/cache-$arm
  leaf $C text_encoder TP4_0_SP8_1_mesh4x8_bf16_FSDP
  leaf $C vae_decoder_t7_h16_w16_pxdenorm TP1_0_mesh4x8_fp32_c42e2d98bd5de
  leaf $C audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 TP1_0_mesh4x8_fp32
  leaf $C vision_tower TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1
  leaf $C vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44 TP1_0_mesh4x8_fp32_c438824acc5c7
  [ -z "$(find $C -maxdepth 4 -xtype l | head -1)" ] || { echo "T1112_PREP broken link under $C"; exit 3; }
done
if [ ! -d $R/jit ]; then
  rm -rf $R/jit.new
  nice -n 19 cp -a --reflink=auto $J $R/jit.new && mv $R/jit.new $R/jit
fi
for f in frames/ex4-first.png cases.json; do
  [ -s $R/in/$(basename $f) ] || cp $I/$f $R/in/$(basename $f)
  cmp -s $I/$f $R/in/$(basename $f) || { echo "T1112_PREP $R/in/$(basename $f) differs from the sweep task's $I/$f"; exit 3; }
done
(cd $R/in && sha256sum ex4-first.png cases.json > SHA256)
[ -e $R/ready ] || date -u +%s > $R/ready
echo "T1112_PREP ok: $T, caches $(ls -d $R/cache-* | xargs -n1 basename | tr '\n' ' '), jit $(ls $R/jit | wc -l) entries, inputs $(cut -c1-12 $R/in/SHA256 | tr '\n' ' ')"
