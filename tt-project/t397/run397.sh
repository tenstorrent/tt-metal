#!/bin/bash
# t397 (copy of t396 run396.sh): run394.sh with the adapter file from T397_LORA (default: the v1.0 adapter that LightX2V's
# minimax_h3_bf16_4step.json reference config uses). One broker job running the unmodified Turbo e2e test on the
# #330 blx01 build, 4x8, 4-step, fox prompt, seed from T394_SEED (t394_seed plugin). Args: <tag> <duration 5|10> <task t2va|fl2va> [keyframe png].
set -o pipefail
F=/var/tmp/fasth3; T=$F/t286; O=$F/t397
# blx01's /home is full, so its tree (t286 build plus the Python-only t288 commits) lives under /var/tmp/fasth3.
case $(hostname -s) in
  g15blx01) W=${T286_W:-$F/t288/b}; VENV=${T286_VENV:-$F/t48/python_env}
            ROOT_MAX=${T286_ROOT_MAX:-88}; FOOT_MAX=${T286_FOOT_MAX:-450}; FOOT="$F" ;;
  *)        W=${T286_W:-/home/smarton/fasth3/t286}; VENV=${T286_VENV:-/home/smarton/fasth3/tt-metal/python_env}
            ROOT_MAX=${T286_ROOT_MAX:-85}; FOOT_MAX=${T286_FOOT_MAX:-140}; FOOT="$T $O $F/cache/dit-h3hf $F/cache/tt-metal-cache-h3hf" ;;
esac
# Run the work in its own process group and kill the whole group on exit or signal, so no pytest
# child outlives the broker job.
if [ -z "$T397_INNER" ]; then
  T397_INNER=1 setsid bash "$0" "$@" & PG=$!
  trap 'kill -TERM -- -$PG 2>/dev/null; sleep 5; kill -KILL -- -$PG 2>/dev/null' EXIT
  trap 'exit 143' TERM; trap 'exit 130' INT
  wait $PG; exit $?
fi
TAG=${1:?tag}; DUR=${2:?duration}; TASK=${3:?task}; KF=${4:-}
[ "$TASK" = fl2va ] && [ ! -e "$KF" ] && { echo "[t397] fl2va needs a keyframe"; exit 4; }
OUT=$O/out_$TAG
[ -e $OUT/PASS ] && { echo "[t397] $TAG already passed"; exit 0; }
# Stop before any large write if / is too full or our outputs and caches have grown too large.
use=$(df --output=pcent / | tail -1 | tr -dc 0-9); [ "$use" -le $ROOT_MAX ] || { echo "[t397] / at $use%"; exit 5; }
gb=$(timeout 120 du -csxBG $FOOT 2>/dev/null | tail -1 | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le $FOOT_MAX ] || { echo "[t397] footprint ${gb}G"; exit 5; }
mkdir -p $OUT $F/tmp
export HOME=$F/home XDG_CACHE_HOME=$F/home/.cache TMPDIR=$F/tmp TORCH_HOME=$F/home/.cache/torch HF_HOME=$F/home/.cache/huggingface HF_HUB_OFFLINE=1
# Weights must be on local disk, checked readable before submit (never /mnt or other network fs).
export MINIMAX_H3_MODEL_PATH=$F/models/MiniMax-H3
case "$(readlink -f $MINIMAX_H3_MODEL_PATH)" in /mnt/*) echo "[t397] refusing network-fs weights"; exit 4;; esac
[ -e $MINIMAX_H3_MODEL_PATH/READ_OK ] || { echo "[t397] no READ_OK in $MINIMAX_H3_MODEL_PATH"; exit 4; }
export MINIMAX_H3_TURBO_LORA_PATH=$F/models/lightx2v-h3-turbo/${T397_LORA:-minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors}
[ -r "$MINIMAX_H3_TURBO_LORA_PATH" ] || { echo "[t397] no adapter $MINIMAX_H3_TURBO_LORA_PATH"; exit 4; }
export MINIMAX_H3_TURBO_TASK=$TASK MINIMAX_H3_TURBO_POINT=768p MINIMAX_H3_TURBO_NFE=4
# The plugin also reads MINIMAX_H3_TURBO_KEYFRAME to pick VAE canvases, so leave it unset for t2va.
unset MINIMAX_H3_TURBO_KEYFRAME; [ -n "$KF" ] && export MINIMAX_H3_TURBO_KEYFRAME=$KF
export TT_METAL_CACHE=$F/cache/tt-metal-cache-h3hf TT_DIT_CACHE_DIR=$F/cache/dit-h3hf
mkdir -p $TT_METAL_CACHE $TT_DIT_CACHE_DIR
cd $W || exit 3
source $VENV/bin/activate || exit 3
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools:$T:$O
K="${DUR}s and 4x8 and not 15s and not 4x32 and not WH"
# Ends pytest before the broker's -t (default for -t 450).
CMD="timeout --foreground -k 10 ${T397_PY_TIMEOUT:-420} python -u -m pytest -sv -p no:cacheprovider -p t286_skipvaewarm -p t394_seed models/tt_dit/tests/models/minimax_h3/test_pipeline_turbo_minimax_h3.py -k '$K'"
echo "[t397] host=$(hostname) commit=$(git -C $W rev-parse HEAD) tag=$TAG lora=$(basename $MINIMAX_H3_TURBO_LORA_PATH) seed=${T394_SEED:-0} dur=$DUR task=$TASK kf=${KF:-none} job=${TTP_RUNNER_JOB:-} $(date -u '+%F %T') UTC" | tee $OUT/run.log
echo "[t397] cmd: $CMD" | tee -a $OUT/run.log
env | grep -E '^(MINIMAX|TT_)' | sort >> $OUT/run.log
T0=$(date +%s)
eval "$CMD" 2>&1 | tee -a $OUT/run.log; rc=${PIPESTATUS[0]}
echo "[t397] process wall $(( $(date +%s) - T0 )) s" | tee -a $OUT/run.log
mv $HOME/h3_turbo_artifacts/${TASK}_turbo_1344x768_${DUR}s_4fwd.mp4 $OUT/ 2>/dev/null
echo "T397_EXIT=$rc" | tee -a $OUT/run.log
[ $rc = 0 ] && touch $OUT/PASS
exit $rc
