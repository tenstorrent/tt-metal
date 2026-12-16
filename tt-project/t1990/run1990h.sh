#!/bin/bash
# Task 1990, job H: which stages each served form runs and which latents its sound is decoded from (driveh1990.py prints one
# T1990PROOF line a clip). One model per process; a composite cache root per model links the cached DiT leaf and the shared ones
# in place (read only), so a leaf miss is caught here before the device opens, not met as a cold conversion.
# usage: run1990h.sh <budget s, 150..570> <label> <model:scene.arm.seed,...> [<model:...> ...]
#   model: lx (LightX2V 4, arm lx) | hf (HyperFlow 8, arm hf) | fl (Flash fast 4, arm fl) | my (Mystic two-pass, arms md mo mb) | eo (old 10Eros, arm eo)
#   scene: momo.   One clip is "momo.lx.42"; dots stand for colons.
# exit: 0 all stages done, 7 a stage stopped or out of time, 6 a stage failed, 3 a file is missing, 2 usage
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; L=${2:?label}; shift 2
Q=/home/smarton/fasth3/data/t1990; QM=/home/smarton/fasth3/data/t1986/in; B=${T1990_BUILD:-/home/smarton/fasth3/data/builds/91b739f8f40b}; W=${T1990_TREE:-/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1990-land}
SM=/home/sulphur/models; UPS=$SM/v1/upscaler.safetensors; V1TM=$SM/v1/v1tm025.safetensors; Q7A=$SM/q7/q7a.safetensors
LXD=$SM/lightx2v-h3-turbo; LXF=$LXD/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors; HFF=$SM/hyperflow/minimax_h3_hyperflow_8step_v1.0.safetensors; FLD=$SM/hyperflow-flash
D1=/home/smarton/fasth3/data; CS=$D1/t1981/dit_cache/minimax-h3
MP=/home/smarton/models/minimax-h3; PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; KILL="timeout --foreground -k 10"
DRV=$Q/job/driveh1990.py
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "t1990: budget outside 150..570"; exit 2; }
[ $# -ge 1 ] || { echo "t1990: no stage"; exit 2; }
# leaf name and where it is cached: legacy-named DiT leaves, read in place
LX_LEAF=transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0
HF_LEAF=transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0
FL_LEAF=transformer_resident_adaln_flash_fl2va_bf16_914cbb9c38f9
MY_LEAF=comfy_pruned_v1tm025_40222982784_resident_adaln
EO_LEAF=comfy_pruned_q7a_40265608072_resident_adaln
leaf_src() {
  case $1 in
    lx) echo $D1/t1707/dit_cache/minimax-h3/$LX_LEAF ;;
    hf) echo $D1/t1007/dit_cache/minimax-h3/$HF_LEAF ;;
    fl) echo /home/sulphur/tt_dit_cache/minimax-h3/minimax-h3/$FL_LEAF ;;
    my) echo $D1/t1007/dit_cache/minimax-h3/$MY_LEAF ;;
    eo) echo $CS/$EO_LEAF ;;
  esac
}
leaf_name() { case $1 in lx) echo $LX_LEAF ;; hf) echo $HF_LEAF ;; fl) echo $FL_LEAF ;; my) echo $MY_LEAF ;; eo) echo $EO_LEAF ;; esac; }
COMMON="audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 audio_encoder_split-weight_wp3 text_encoder vae_decoder_t7_h16_w16_pxdenorm vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44 vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc vision_tower"
for f in $DRV $Q/job/unset.inc $QM/prompt.txt $QM/home.png $W/.git $B/build_Release/lib $MP; do
  [ -e $f ] || { echo "t1990: missing $f"; exit 3; }
done
[ "$(git -C $W rev-parse HEAD | cut -c1-12)" = "${T1990_HEAD:-8f14ca6224ce}" ] || { echo "t1990: tree is not 8f14ca6224ce"; exit 3; }
for st in "$@"; do
  m=${st%%:*}
  case $m in
    lx) need="$LXF" ;;
    hf) need="$HFF" ;;
    fl) need="$FLD/fl2va_bf16/config.json $FLD/fl2va_bf16/diffusion_pytorch_model.safetensors.index.json" ;;
    my) need="$V1TM $UPS" ;;
    eo) need="$Q7A" ;;
    *) echo "t1990: unknown model in $st"; exit 2 ;;
  esac
  for f in $need $(leaf_src $m)/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json; do
    [ -e $f ] || { echo "t1990: missing $f"; exit 3; }
  done
  for f in $COMMON; do [ -e $CS/$f ] || { echo "t1990: missing $CS/$f"; exit 3; }; done
done
mkdir -p $Q/cwd $Q/tmp
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "t1990: cwd holds a tree"; exit 3; }
source $PYBIN/activate
source $Q/job/unset.inc
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_AUDIO_T_SHARD=0
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32
export PYTHONPATH=$W:$B/ttnn:$B/tools MINIMAX_H3_MODEL_PATH=$MP T1990_IN_MOMO=$QM
MM="MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY"
JDL=$((START + BUDGET - 30)); [ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $JDL ] || JDL=$((BROKER_JOB_DEADLINE - 30))
STOP=0; CUR=; PID=; RC=0
trap 'STOP=1; [ -z "$CUR" ] || touch $CUR/stop 2>/dev/null' TERM INT
for st in "$@"; do
  M=${st%%:*}; PLAN=${st#*:}; PLAN=${PLAN//./:}
  O=$Q/out/h-$M; mkdir -p $O; CUR=$O
  miss=0; for x in ${PLAN//,/ }; do IFS=: read -r sc a s <<< "$x"; [ -e $O/done-$sc-$a-s$s.json ] || miss=1; done
  [ $miss = 1 ] || { echo "t1990: $st: every clip is there"; continue; }
  rm -f $O/stop $O/failed $O/done $O/stopped
  left=$((JDL - $(date +%s)))
  if [ $STOP = 1 ] || [ $left -lt 120 ]; then echo "t1990: $st: not started, $left s left"; touch $O/stopped; [ $RC = 6 ] || RC=7; continue; fi
  # this model's cache root: the shared leaves and its own DiT leaf linked in place; a name already there is left as it is
  C=$Q/cache/$M; mkdir -p $C/minimax-h3
  for f in $COMMON; do { [ -e $C/minimax-h3/$f ] || [ -L $C/minimax-h3/$f ]; } || ln -s $CS/$f $C/minimax-h3/$f; done
  LN=$(leaf_name $M); { [ -e $C/minimax-h3/$LN ] || [ -L $C/minimax-h3/$LN ]; } || ln -s "$(leaf_src $M)" $C/minimax-h3/$LN
  [ -e $C/minimax-h3/$LN/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json ] || { echo "t1990: $st: the cache leaf $LN does not resolve"; RC=6; continue; }
  unset H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT MINIMAX_H3_LOWRES_UPSCALER MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LORA_PATH MINIMAX_H3_FLASH_PATH MINIMAX_H3_FLASH_STEPS_JOB \
    T1990_CLASS T1990_LORA T1990_VIDEO_SHIFT T1990_AUDIO_SHIFT T1990_FLASH_PATH $MM
  case $M in
    lx) export T1990_CLASS=turbo T1990_LORA=$LXF T1990_VIDEO_SHIFT=6.0 ;;                       # h3.TURBO_ADAPTERS['h3-fast']: shift 6, audio shift the file's
    hf) export T1990_CLASS=turbo T1990_LORA=$HFF T1990_VIDEO_SHIFT=12.0 T1990_AUDIO_SHIFT=3.0 ;; # h3.HYPERFLOW_ADAPTERS
    fl) export T1990_CLASS=flash T1990_FLASH_PATH=$FLD ;;
    my) export T1990_CLASS=base H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=$V1TM MINIMAX_H3_LOWRES_UPSCALER=$UPS
        export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi ;;
    eo) export T1990_CLASS=base H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=$Q7A MINIMAX_H3_LOWRES_STEPS=0 ;;
  esac
  export TT_DIT_CACHE_DIR=$C T1990_ROOT=$O T1990_DEADLINE=$JDL T1990_PLAN=$PLAN
  PYT="$PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1990"
  RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  echo "t1990: $st: start, $left s left, log $RUNLOG"
  ( cd $Q/cwd && exec $KILL $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
  PID=$!; wait $PID; r=$?
  [ $STOP = 1 ] && { wait $PID; r=$?; }
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
  # the pipeline's own stage lines and the proof lines of every clip, into the broker job's own log
  grep -E "_host_log:[0-9]+ - (fl2va|t2va|ref2va).* steps|_host_log:[0-9]+ - low-res first stage|_host_log:[0-9]+ - refine pass" $RUNLOG | sed 's/^.*_host_log:[0-9]* - /pipeline: /' | cut -c1-300
  grep -o "T1990PROOF .*" $RUNLOG | cut -c1-900
  tail -n 6 $RUNLOG | cut -c1-300
  if [ -e $O/done ]; then echo "t1990: $st: done"
  elif [ -e $O/stopped ] || [ $STOP = 1 ]; then echo "t1990: $st: stopped (rc $r)"; [ $RC = 6 ] || RC=7
  else echo "t1990: $st: failed (rc $r)"; RC=6; fi
done
echo "t1990: job $L exit $RC after $(( $(date +%s) - START )) s"
exit $RC
