#!/bin/bash
# Task 2016: which pass's sound an unpatched two-pass Mystic 8 + 3 LCM request returns on the ltx-rt tip (drive2016.py prints one
# T2016PROOF line a clip). One model load; a composite cache root links the cached DiT leaf and the shared ones in place (read
# only), so a leaf miss is caught here before the device opens, not met as a cold conversion. From task 1990's run1990h.sh.
# usage: run2016.sh <budget s, 150..570> <label> <my:scene.arm.seed,...>
#   model: my (Mystic 0.25 fuse two-pass, arms default off)   scene: momo.   One clip is "momo.default.42"; dots stand for colons.
# exit: 0 all stages done, 7 a stage stopped or out of time, 6 a stage failed, 3 a file is missing, 2 usage
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; L=${2:?label}; shift 2
Q=/home/smarton/fasth3/data/t2016; QM=/home/smarton/fasth3/data/t1986/in; B=/home/smarton/fasth3/data/builds/91b739f8f40b; W=$Q/tree
HEAD=c24324150f4f
SM=/home/sulphur/models; UPS=$SM/v1/upscaler.safetensors; V1TM=$SM/v1/v1tm025.safetensors
D1=/home/smarton/fasth3/data; CS=$D1/t1981/dit_cache/minimax-h3
MP=/home/smarton/models/minimax-h3; PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; KILL="timeout --foreground -k 10"
DRV=$Q/job/drive2016.py
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "t2016: budget outside 150..570"; exit 2; }
[ $# -ge 1 ] || { echo "t2016: no stage"; exit 2; }
# leaf name and where it is cached: the legacy-named DiT leaf, read in place
MY_LEAF=comfy_pruned_v1tm025_40222982784_resident_adaln
MY_SRC=$D1/t1007/dit_cache/minimax-h3/$MY_LEAF
COMMON="audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 audio_encoder_split-weight_wp3 text_encoder vae_decoder_t7_h16_w16_pxdenorm vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44 vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc vision_tower"
for f in $DRV $Q/job/unset.inc $QM/prompt.txt $QM/home.png $W/.git $B/build_Release/lib $MP; do
  [ -e $f ] || { echo "t2016: missing $f"; exit 3; }
done
[ "$(git -C $W rev-parse HEAD | cut -c1-12)" = "$HEAD" ] || { echo "t2016: tree is not $HEAD"; exit 3; }
for st in "$@"; do
  m=${st%%:*}
  [ "$m" = my ] || { echo "t2016: unknown model in $st"; exit 2; }
  for f in $V1TM $UPS $MY_SRC/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json; do
    [ -e $f ] || { echo "t2016: missing $f"; exit 3; }
  done
  for f in $COMMON; do [ -e $CS/$f ] || { echo "t2016: missing $CS/$f"; exit 3; }; done
done
mkdir -p $Q/cwd $Q/tmp
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "t2016: cwd holds a tree"; exit 3; }
source $PYBIN/activate
source $Q/job/unset.inc
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_AUDIO_T_SHARD=0
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32
export PYTHONPATH=$W:$B/ttnn:$B/tools MINIMAX_H3_MODEL_PATH=$MP T2016_IN_MOMO=$QM
JDL=$((START + BUDGET - 30)); [ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $JDL ] || JDL=$((BROKER_JOB_DEADLINE - 30))
STOP=0; CUR=; PID=; RC=0
trap 'STOP=1; [ -z "$CUR" ] || touch $CUR/stop 2>/dev/null' TERM INT
for st in "$@"; do
  M=${st%%:*}; PLAN=${st#*:}; PLAN=${PLAN//./:}
  O=$Q/out/$M; mkdir -p $O; CUR=$O
  miss=0; for x in ${PLAN//,/ }; do IFS=: read -r sc a s <<< "$x"; [ -e $O/done-$sc-$a-s$s.json ] || miss=1; done
  [ $miss = 1 ] || { echo "t2016: $st: every clip is there"; continue; }
  rm -f $O/stop $O/failed $O/done $O/stopped
  left=$((JDL - $(date +%s)))
  if [ $STOP = 1 ] || [ $left -lt 120 ]; then echo "t2016: $st: not started, $left s left"; touch $O/stopped; [ $RC = 6 ] || RC=7; continue; fi
  # the cache root: the shared leaves and the Mystic DiT leaf linked in place; a name already there is left as it is
  C=$Q/cache/$M; mkdir -p $C/minimax-h3
  for f in $COMMON; do { [ -e $C/minimax-h3/$f ] || [ -L $C/minimax-h3/$f ]; } || ln -s $CS/$f $C/minimax-h3/$f; done
  { [ -e $C/minimax-h3/$MY_LEAF ] || [ -L $C/minimax-h3/$MY_LEAF ]; } || ln -s $MY_SRC $C/minimax-h3/$MY_LEAF
  [ -e $C/minimax-h3/$MY_LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json ] || { echo "t2016: $st: the cache leaf $MY_LEAF does not resolve"; RC=6; continue; }
  # Mystic as served: the fused file, the learned upscaler, the matmul settings of its preset. MINIMAX_H3_REFINE_SOUND stays unset
  # here (unset.inc); the driver sets it per clip for arm off only.
  export H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=$V1TM MINIMAX_H3_LOWRES_UPSCALER=$UPS
  export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
  export TT_DIT_CACHE_DIR=$C T2016_ROOT=$O T2016_DEADLINE=$JDL T2016_PLAN=$PLAN
  PYT="$PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t2016"
  RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  echo "t2016: $st: start, $left s left, log $RUNLOG"
  ( cd $Q/cwd && exec $KILL $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
  PID=$!; wait $PID; r=$?
  [ $STOP = 1 ] && { wait $PID; r=$?; }
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
  # the pipeline's own stage lines and the proof lines of every clip, into the broker job's own log
  grep -E "_host_log:[0-9]+ - (fl2va|t2va|ref2va).* steps|_host_log:[0-9]+ - low-res first stage|_host_log:[0-9]+ - refine pass" $RUNLOG | sed 's/^.*_host_log:[0-9]* - /pipeline: /' | cut -c1-300
  grep -o "T2016PROOF .*" $RUNLOG | cut -c1-1100
  tail -n 6 $RUNLOG | cut -c1-300
  if [ -e $O/done ]; then echo "t2016: $st: done"
  elif [ -e $O/stopped ] || [ $STOP = 1 ]; then echo "t2016: $st: stopped (rc $r)"; [ $RC = 6 ] || RC=7
  else echo "t2016: $st: failed (rc $r)"; RC=6; fi
done
echo "t2016: job $L exit $RC after $(( $(date +%s) - START )) s"
exit $RC
