#!/bin/bash
# t1101 device job: drive_t1101.py on the Mystic 0.25 file: the shortened two-pass recipe, hedgehog seed 42 and alley
# seed 6, every forward dense. One model load. Usage: run1101.sh <commit> <group> [<budget s>|check]
#   group p1 = the first passes (896x512, 736x416 and 640x480 at 4 lcm forwards, 640x480 at 8), latents kept
#   group b  = the second passes (3 and 2 lcm forwards) on the plain (bicubic) upscales, at 1344x768 and 1024x768
#   group l  = the same on the learned upscales
# Tree: the copy of <commit> under the task's data folder, on task 889's build; the exports below are run1094.sh's.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1101; D=$P/t1101
case "$LABEL" in p1|b|l) ;; *) echo "T1101_INPUT group $LABEL is not p1, b or l"; exit 2;; esac
B=$P/worktrees/t889; BUILD=$(cat $P/t889/COMMIT.build)
W=$R/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1101_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ -n "$want" ] && [ "${want:0:12}" = "${SHA:0:12}" ] || { echo "T1101_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1101_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1101_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }

source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$R/jit
unset CI H3_VAE_TILE_OVERLAP H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS \
  H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS SLURM_JOB_ID \
  H3_VAE_ASSEMBLE_BESIDE_DECODE H3_SOL_COUNT_LOWRES MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE \
  TT_DIT_HOST_BUFFER_POOL_MB TT_DIT_HOST_BUFFER_SPARES MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH \
  MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY \
  MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 \
  MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED \
  H3_VAE_DECODER_MM_FIDELITY MINIMAX_H3_FOLD_NORM_WEIGHT LTX_EXPORT_PRESET LTX_EXPORT_CRF LTX_EXPORT_LOSSLESS \
  MINIMAX_H3_SAMPLER H3_SOL_DENSE_JOB H3_SOL_DENSE_STEPS_JOB MINIMAX_H3_REFINE_STEPS
# every forward dense: H3_SOL_ATTN=0 is the off switch (dense ring attention). Unset, these files run Sol by default
# (policy.SOL_DEFAULT_ON), which the driver refuses: job 887 ended on that assertion. No low-res stage, AdaLN rows
# as task 1094's jobs had them (160; group p1 needs 36 + 72 + 27, groups b and l 27 + 18)
export H3_SOL_ATTN=0 MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160 MINIMAX_H3_LOWRES_STEPS=0
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_PROMPT_REUSE=0 TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$R/dit_cache/minimax-h3

inputs() {  # $1 = file name: the group's frames, first-pass latents and upscales
  local O=$R/out/${SHA:0:12}-$1 k a sizes=
  INPUTS=
  case $LABEL in p1) sizes="896x512 736x416 640x480 1024x768";; *) sizes="1344x768 1024x768";; esac
  for k in c4-s42 ca-s6; do
    for a in $sizes; do INPUTS="$INPUTS $R/frames/$a/$k-f0.png $R/frames/$a/$k-f242.png"; done
    [ $LABEL = p1 ] || for a in p4x896 p4x736 p4x640 p8x640; do
      INPUTS="$INPUTS $O/p1-$a-fl-$k.safetensors"
      # the hedgehog's upscales must be there; the alley's may follow in a later job (the driver renders what has its input)
      [ $k != c4-s42 ] || INPUTS="$INPUTS $O/up-$LABEL-$a-fl-$k.safetensors"
    done
  done
}
prepare() {  # $1 = file name; sets the file's switches and checks its inputs
  inputs $1
  export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/$1.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
  local LEAF=$E/comfy_pruned_$1_$(stat -Lc %s $H3_TRANSFORMER_FILE 2>/dev/null)_resident_adaln f
  for f in $H3_TRANSFORMER_FILE $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer \
    $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
    $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $E/vision_tower/TP4_0_SP8_1_mesh4x8_bf16_c219b85170ae1 \
    $E/vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44/TP1_0_mesh4x8_fp32_c438824acc5c7 \
    $LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json $D/cases.json $D/sigmas.json $D/drive_t1101.py $TT_METAL_CACHE $INPUTS; do
    [ -e "$f" ] || { echo "T1101_INPUT missing $f"; return 3; }
  done
  [ -z "$(find $R/dit_cache -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1101_INPUT broken link under $R/dit_cache"; return 3; }
}
prepare v1tm025 || exit 3
[ "$BUDGET" != check ] || { echo "T1101 check ok: $SHA on build $BUILD"; exit 0; }

RC=0
run_one() {  # $1 = file, $2 = least seconds worth starting with
  local FILE=$1 O=$R/out/${SHA:0:12}-$1 left prc
  left=$((START + BUDGET - $(date +%s)))
  [ $left -ge $2 ] || { echo "T1101 $FILE: $left s left, under $2: not started"; return 0; }
  prepare $FILE || { RC=3; return 0; }
  mkdir -p $O/batch/home; cd $O/batch || { RC=3; return 0; }
  [ ! -e $D/plain.skip ] || export T1101_NO_B=1  # task 1100: the learned upscaler is needed, so no plain leftovers
  export HOME=$O/batch/home T1101_ROOT=$O T1101_DEADLINE=$((START + BUDGET - 25)) T1101_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*} \
    T1101_FILE=$FILE T1101_CASES=$D/cases.json T1101_FRAMES=$R/frames T1101_GROUP=$LABEL T1101_SIGMAS=$D/sigmas.json
  printf '%s=%s\n' FILE "$FILE" SHA "$SHA" LABEL "$LABEL" left "$left" job "$T1101_JOB" rows "$MINIMAX_H3_ADALN_PRECOMPUTE_ROWS" \
    lowres_steps "$MINIMAX_H3_LOWRES_STEPS" sol_attn "$H3_SOL_ATTN" transformer "$H3_TRANSFORMER_FILE" cache "$TT_METAL_CACHE"
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1101_job.py
  cp $D/drive_t1101.py $DRV
  timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
    --timeout=$((left - 15)) "$DRV" -k test_t1101 2>&1 | tee run.last.log | tee -a run.log
  prc=${PIPESTATUS[0]}
  rm -f $DRV
  if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
    echo "T1101 $FILE: ok, marker $(cd $O && ls done idle stopped 2>/dev/null | tr '\n' ' ')"
  elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
    echo "T1101 $FILE: stopped by the clock or a signal (rc $prc): resumable"; RC=7
  else
    echo "T1101_PYTEST_FAIL $FILE rc=$prc"; [ $RC != 0 ] || RC=6
  fi
}
run_one v1tm025 60
exit $RC
