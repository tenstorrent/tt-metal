#!/bin/bash
# t932 one-time set-up (CPU only, no device): the data folder, the converted-weights links and the code snapshot.
#   setup932.sh [commit=COMMIT.t932]
# Converted weights under $R/dit_cache/minimax-h3: the Non-Turbo transformer is a reflink copy of sulphur's leaf
# (read in place, nothing written there; same btrfs, so no new blocks), the rest are links to the entries #772 used.
# Code: $R/snap/<short sha> = links into worktrees/t932 with models/tt_dit a real copy of the commit (as t769's
# snap769.sh), so a queued job runs that commit's model code however the worktree moves on.
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t932; W=$P/worktrees/t932; R=/home/smarton/fasth3/data/t932
SRC=/home/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3; A=/home/smarton/fasth3/data/t772/dit_cache/all/minimax-h3
F=/home/sulphur/models/v1/v1n.safetensors
E=$R/dit_cache/minimax-h3; mkdir -p $E $R/tmp $R/out $R/snap
N=comfy_pruned_v1n_$(stat -Lc %s $F)_resident_adaln; L=TP4_0_SP8_1_mesh4x8_bf16
if [ ! -r $E/$N/$L/cache_dict.json ]; then
  [ -r $SRC/$N/$L/cache_dict.json ] || { echo "no converted Non-Turbo weights at $SRC/$N/$L"; exit 3; }
  mkdir -p $E/$N; rm -rf $E/$N/$L.tmp
  cp -r --reflink=always --no-preserve=mode,ownership $SRC/$N/$L $E/$N/$L.tmp
  [ "$(ls $E/$N/$L.tmp | wc -l)" = "$(ls $SRC/$N/$L | wc -l)" ] || { echo "copy of $N is short"; exit 3; }
  mv $E/$N/$L.tmp $E/$N/$L
fi
for c in text_encoder vae_decoder_t7_h16_w16_pxdenorm vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44 \
  audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 vision_tower; do
  mkdir -p $E/$c
  for v in $A/$c/*; do [ -d "$v" ] || continue; n=$(basename "$v"); [ -e $E/$c/$n ] || ln -s "$(readlink -f "$v")" $E/$c/$n; done
done
sha=$(git -C $W rev-parse "${1:-$(cat $D/COMMIT.t932)}^{commit}"); S=$R/snap/${sha:0:9}
if [ ! -e $S ]; then
  T=$S.tmp; rm -rf $T; mkdir -p $T/models
  for e in $W/* $W/.[!.]*; do b=$(basename "$e"); [ -e "$e" ] && [ "$b" != .git ] && [ "$b" != models ] && ln -s "$e" "$T/$b"; done
  for e in $W/models/* $W/models/.[!.]*; do b=$(basename "$e"); [ -e "$e" ] && [ "$b" != tt_dit ] && ln -s "$e" "$T/models/$b"; done
  git -C $W archive $sha models/tt_dit | tar -x -C $T
  echo $sha > $T/SNAP_HEAD; mv $T $S
fi
echo "weights $E/$N/$L ($(ls $E/$N/$L | wc -l) files); snapshot $S"
ls -la $E/*/ | grep -E '^l|^d.* TP' | awk '{print $9, $10, $11}'
