#!/bin/bash
# Task 2001 on the yyz2-c21u08 lane: the body of one broker job (sent with templates/broker-box/send.sh, which wraps it
# in the kit's job.sh) = the stages named, one model load (one process) per stage. It is run2001.sh with the lane's
# paths (build, venv, models, the lane's shared weight cache and kernel cache); the keys per model are run2001.sh's.
# usage: run2001c.sh <budget s, 150..570> <label> <model:arms:seeds>...
#   model: base (full H3) | lx (LightX2V first + last adapter on base) | hf (HyperFlow adapter on base) |
#          fl (HyperFlow Flash); all on the serve line c3aa12b56948 (this task's own copy, t2001/trees)
# Disk: /mnt/raid keeps 200 G free (message id 6345; the stop line here is 205 G, as task 1999's). A stage whose
#   transformer leaf is not in the lane's cache is refused while building it (62 GiB, one shot) would go under that
#   line; a transformer or text encoder leaf that starts to build without that room is stopped and its staging folder
#   removed.
# exit: 0 all stages done, 7 a stage stopped or out of time (send again: clips that are done are skipped), 6 a stage
#   failed, 75 refused before anything was opened (a file is missing, no disk room, usage: the line says REFUSED)
set -uo pipefail
START=$(date +%s); BUDGET=${1:-0}; L=${2:-nolabel}; shift 2 2>/dev/null
T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t2001; K=91b739f8f40b; B=$T/build-$K; TREE=c3aa12b56948; W=$Q/trees/$TREE
AD=$T/models/lightx2v-h3-turbo; LX=$AD/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors; HF=$AD/minimax_h3_hyperflow_8step_v1.0.safetensors
FL=$T/models/flash  # the lane's HyperFlow Flash (fl2va_bf16 inside), sha256 equal to blx04's
MP=$T/models/minimax-h3; PYBIN=$T/venv/bin; KILL="timeout --foreground -k 10"
DRV=$Q/job/drive2001.py; C=$T/cache/dit; LEAFS=$C/minimax-h3; MESH=TP4_0_SP8_1_mesh4x8_bf16; LINE=205; BIG=64
mkdir -p $Q/out $Q/cwd $Q/tmp || exit 75
JL=$Q/out/job-$L.log
say() { echo "$*" | tee -a $JL; }
refuse() { say "t2001: REFUSED $L: $*"; exit 75; }
free() { df -BG --output=avail $T 2>/dev/null | tail -n 1 | tr -dc 0-9; }
leaf() { case $1 in
  base) echo transformer_resident_adaln ;;
  lx) echo transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0 ;;
  hf) echo transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0 ;;
  fl) echo transformer_resident_adaln_flash_fl2va_bf16_914cbb9c38f9 ;;
esac; }
{ [[ $BUDGET =~ ^[0-9]+$ ]] && [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || refuse "budget outside 150..570"
[ $# -ge 1 ] || refuse "no stage"
for f in $T/DONE-build-$K $DRV $Q/job/unset.inc $Q/in/prompt.txt $Q/in/first.png $Q/in/last.png $B/build_Release/lib \
    $MP $LEAFS $PYBIN/python $W/COMMIT $W/pytest.ini; do
  [ -e $f ] || refuse "missing $f"
done
[ "$(cut -c1-12 $W/COMMIT)" = "$TREE" ] || refuse "$W is not $TREE"
F0=$(free); [[ $F0 =~ ^[0-9]+$ ]] || refuse "no free space reading of $T"
[ "$F0" -ge 200 ] || refuse "$T has $F0 G free, under the floor of 200 G"
ROOM=0; [ $((F0 - BIG)) -ge $LINE ] && ROOM=1
for st in "$@"; do
  m=${st%%:*}
  case $m in
    base) need= ;;
    lx) need=$LX ;;
    hf) need=$HF ;;
    fl) need=$FL/fl2va_bf16/config.json ;;
    *) refuse "unknown model in $st" ;;
  esac
  for f in $need; do [ -e $f ] || refuse "missing $f"; done
  [ -e $LEAFS/$(leaf $m)/$MESH/cache_dict.json ] || [ $ROOM = 1 ] \
    || refuse "$st: leaf $(leaf $m) is not in $LEAFS and building it (62 GiB) from $F0 G free goes under the $LINE G line"
done
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || refuse "cwd holds a tree"
ln -sfn $W/models $Q/cwd/models || refuse "no models link in cwd"  # kernel sources (models/tt_dit/layers/kernels/*.cpp) are looked up from the cwd: job 309 failed without it
source $PYBIN/activate
source $Q/job/unset.inc
export HOME=$T/home TT_METAL_CACHE=$T/cache/jit  # the lane's kernel cache, as the lane's other jobs
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_AUDIO_T_SHARD=0
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32
export MINIMAX_H3_MODEL_PATH=$MP TT_DIT_CACHE_DIR=$C T2001_IN=$Q/in
MM="MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_SDPA_MM_FIDELITY"
JDL=$((START + BUDGET - 30)); [ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $JDL ] || JDL=$((BROKER_JOB_DEADLINE - 30))
STOP=0; CUR=; PID=; RC=0
trap 'STOP=1; [ -z "$CUR" ] || touch $CUR/stop 2>/dev/null' TERM INT
say "t2001: job $L on $(hostname -s): $*; $F0 G free, build $K, tree $TREE, $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
for st in "$@"; do
  M=${st%%:*}; R=${st#*:}; ARMS=${R%%:*}; SEEDS=${R#*:}
  O=$Q/out/$M; mkdir -p $O; CUR=$O
  miss=0; for a in ${ARMS//,/ }; do for s in ${SEEDS//,/ }; do [ -e $O/done-$a-s$s.json ] || miss=1; done; done
  [ $miss = 1 ] || { say "t2001: $st: every clip is there"; continue; }
  rm -f $O/stop $O/failed $O/done $O/stopped
  left=$((JDL - $(date +%s)))
  if [ $STOP = 1 ] || [ $left -lt 120 ]; then say "t2001: $st: not started, $left s left"; touch $O/stopped; [ $RC = 6 ] || RC=7; continue; fi
  unset H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT MINIMAX_H3_LOWRES_UPSCALER MINIMAX_H3_LOWRES_STEPS $MM
  unset MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT T2001_ADAPTER T2001_FLASH
  export T2001_KIND=plain
  case $M in
    base) : ;;  # base H3 weights, the tree's full-checkpoint defaults (HiFi2), as serving builds 'h3'
    lx) export T2001_KIND=turbo T2001_ADAPTER=$LX MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_VIDEO_SHIFT=6.0 MINIMAX_H3_LOWRES_STEPS=0 ;;
    hf) export T2001_KIND=turbo T2001_ADAPTER=$HF MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_VIDEO_SHIFT=12.0 MINIMAX_H3_AUDIO_SHIFT=3.0 MINIMAX_H3_LOWRES_STEPS=0 ;;
    fl) export T2001_KIND=flash T2001_FLASH=$FL ;;  # HyperFlow Flash's own weights, no adapter, no shift keys
  esac
  export PYTHONPATH=$W:$B/ttnn:$B/tools T2001_ROOT=$O T2001_DEADLINE=$JDL T2001_ARMS=$ARMS T2001_SEEDS=$SEEDS
  PYT="$PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t2001"
  RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  say "t2001: $st: start, $left s left, tree $TREE, log $RUNLOG"
  MARK=$Q/tmp/start-$L; touch $MARK
  ( cd $Q/cwd && exec $KILL $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
  PID=$!
  if [ $ROOM = 0 ]; then  # no room for a big leaf: stop the stage when one starts to build after all
    ( while kill -0 $PID 2>/dev/null; do
        sleep 5
        d=; for k in $(cat /proc/$PID/task/$PID/children 2>/dev/null); do  # this job's own process only: the staging name holds its pid
          d=$(find $LEAFS/transformer_resident_adaln* $LEAFS/text_encoder -maxdepth 1 -name ".*.staging-$k-*" -newer $MARK 2>/dev/null | head -n 1)
          [ -z "$d" ] || break
        done
        [ -n "$d" ] || continue
        echo "$d" > $O/noroom; kill -TERM $PID 2>/dev/null; sleep 2  # the driver only notes a TERM: end its process
        kill -KILL $(cat /proc/$PID/task/$PID/children 2>/dev/null) 2>/dev/null; break
      done ) &
  fi
  wait $PID; r=$?
  [ $STOP = 1 ] && { wait $PID; r=$?; }
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300; tail -n 6 $RUNLOG | cut -c1-300
  if [ -e $O/noroom ]; then
    d=$(cat $O/noroom); rm -f $O/noroom; sleep 3
    say "t2001: $st: failed: a big leaf started to build with $F0 G free ($d): stopped, staging folder removed"
    [[ $d == $LEAFS/*/.*.staging-* ]] && rm -rf "$d"
    touch $O/failed; RC=6
  elif [ -e $O/done ]; then say "t2001: $st: done"; echo "$TREE $L ${BROKER_JOB_ID:-}" > $O/tree-$ARMS.txt
  elif [ -e $O/stopped ] || [ $STOP = 1 ]; then say "t2001: $st: stopped (rc $r)"; [ $RC = 6 ] || RC=7
  else say "t2001: $st: failed (rc $r): $(grep -m 1 -E 'Error|FAILED|Traceback' $RUNLOG | cut -c1-200)"; RC=6; fi
done
say "t2001: job $L exit $RC after $(( $(date +%s) - START )) s, $(free) G free"
exit $RC
