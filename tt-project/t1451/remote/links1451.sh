#!/bin/bash
# links1451.sh (runs on the exabox login node): fingerprints of the two converted leaves exabox already has, links to
# them under t1451's own cache folder when they equal blx04's, the upscaler's size, a background size read of the
# top-level folders du1451.sh did not size. Writes only under /data/smarton/fasth3/t1451.
F=/data/smarton/fasth3; L=$F/t1451; A=$F/dit_cache/all/minimax-h3
fp() { d=$1; shift; ( cd "$d" 2>/dev/null || { echo "absent $d"; exit 0; }
  echo "files $(find -L . -maxdepth 1 -type f | wc -l)"
  echo "list $(find -L . -maxdepth 1 -type f ! -name cache_dict.json -printf '%f %s\n' | LC_ALL=C sort | sha256sum | cut -c1-16)"
  for f in "$@"; do echo "$f $(stat -L -c %s "$f" 2>/dev/null) $(sha256sum "$f" 2>/dev/null | cut -c1-16)"; done ); }
date -u +%T
TE=text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP; AD=audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32
echo TE; te=$(fp $A/$TE cache_dict.json layers.0.mlp.down_proj.weight.tensorbin layers.0.input_layernorm.weight.tensorbin); echo "$te"
echo AD; ad=$(fp $A/$AD cache_dict.json dec_in_proj.weight.tensorbin decoder.act_post.ab.tensorbin); echo "$ad"
mkdir -p $L/dit_cache/minimax-h3 $L/twins $L/in
link() { want=$1; got=$2; leaf=$3
  if [ "$want" = "$(echo "$got" | tr '\n' ' ')" ]; then
    mkdir -p "$L/dit_cache/minimax-h3/$(dirname "$leaf")"
    [ -e "$L/dit_cache/minimax-h3/$leaf" ] || ln -s "$(readlink -f "$A/$leaf")" "$L/dit_cache/minimax-h3/$leaf"
    echo "LINKED $leaf -> $(readlink -f "$L/dit_cache/minimax-h3/$leaf")"
  else echo "DIFFERS $leaf: no link (the node converts it)"; fi; }
link "$WANT_TE" "$te" $TE
link "$WANT_AD" "$ad" $AD
ls -l $L/upscaler | tail -n +2 | cut -c20-
ls $A | head -40
[ -e $L/du-extra.txt ] || ( cd $F && nohup timeout 900 du -sm ccache cpm-cache uv-cache uv-python > $L/du-extra.tmp 2>&1; mv $L/du-extra.tmp $L/du-extra.txt ) > /dev/null 2>&1 &
squeue -u smarton -h -o '%i %j %T %N %R %L' | head -12
