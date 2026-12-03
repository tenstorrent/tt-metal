#!/bin/bash
# t1257 prep, CPU only: the data folder of main's arm. Reads other tasks' and sulphur's folders, writes only under R.
set -eo pipefail
SHA=ef845e9eb28a370e7f7c19f3cba6dd46803dddc5
G=/home/smarton/fasth3/tt-metal
R=/home/smarton/fasth3/data/t1257
mkdir -p $R/tmp $R/out $R/frames
for f in ex4-first.png ex4-last.png; do [ -e $R/frames/$f ] || cp /home/smarton/fasth3/data/t1227/frames/$f $R/frames/$f; done
[ -e $R/cases.json ] || cp /home/smarton/fasth3/data/t1227/cases.json $R/cases.json
W=$R/tree-main-${SHA:0:12}
if [ "$(cat $W/COMMIT 2>/dev/null)" != $SHA ]; then
  [ ! -e $W ] && [ ! -e $W.new ] || { echo "prep: $W or $W.new exists without the commit mark: look first"; exit 2; }
  mkdir $W.new
  git -C $G archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
  echo $SHA > $W.new/COMMIT
  mv $W.new $W
fi
if [ ! -e $R/jit-main ]; then
  [ ! -e $R/jit-main.new ] || { echo "prep: $R/jit-main.new exists: look first"; exit 2; }
  nice -n 19 cp -a --reflink=auto /home/smarton/fasth3/data/t1200/jit-main $R/jit-main.new
  mv $R/jit-main.new $R/jit-main
fi
# weight leaves: real folders of ours holding links, so main can never write into another folder
C=$R/dit_cache-main/minimax-h3
T=transformer_ref_resident_adaln_minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16_e470d3043fb3_x1.0
K=TP4_0_SP8_1_mesh4x8_bf16
S=/home/sulphur/tt_dit_cache/minimax-h3/minimax-h3/$T/$K
[ -f $S/cache_dict.json ] || { echo "prep: no complete leaf at $S"; exit 3; }
mkdir -p $C/$T/$K
for f in $S/*; do ln -sfn $f $C/$T/$K/$(basename $f); done
[ "$(ls $S | wc -l)" = "$(ls $C/$T/$K | wc -l)" ] || { echo "prep: link count differs"; exit 3; }
C60=/home/smarton/fasth3/data/t1060/dit_cache/minimax-h3
C08=/home/smarton/fasth3/data/t1108/dit_cache/minimax-h3
for leaf in $C60/audio_decoder_* $C60/text_encoder $C60/vae_decoder_* $C08/vae_encoder_*; do
  n=$(basename $leaf); mkdir -p $C/$n
  for k in $leaf/*; do [ -e $C/$n/$(basename $k) ] || ln -s $(readlink -f $k) $C/$n/$(basename $k); done
done
[ -f $C/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP/cache_dict.json ] || { echo "prep: no text encoder leaf"; exit 3; }
echo "prep: ok $(ls $C | wc -l) leaves, tree $(cat $W/COMMIT | cut -c1-12), jit $(ls $R/jit-main | wc -l) entries"
