#!/bin/bash
# t395: one broker job on the #394 blx01 build (931b486dce), 4x8: t2va seed T395_SEED on the base
# MiniMax-H3 pipeline without the Turbo adapter (test_t395_base_seed.py, copied into the tree for the
# job and removed on exit). Args: <tag>.
set -o pipefail
F=/var/tmp/fasth3; T=$F/t286; O=$F/t395
W=${T286_W:-$F/t288/b}; VENV=${T286_VENV:-$F/t48/python_env}
TD=models/tt_dit/tests/models/minimax_h3; TF=$TD/test_t395_base_seed.py
# Run the work in its own process group and kill the whole group on exit or signal, so no pytest
# child outlives the broker job.
if [ -z "$T395_INNER" ]; then
  T395_INNER=1 setsid bash "$0" "$@" & PG=$!
  trap 'kill -TERM -- -$PG 2>/dev/null; sleep 5; kill -KILL -- -$PG 2>/dev/null; rm -f $W/$TF' EXIT
  trap 'exit 143' TERM; trap 'exit 130' INT
  wait $PG; exit $?
fi
TAG=${1:?tag}
OUT=$O/out_$TAG
[ -e $OUT/PASS ] && { echo "[t395] $TAG already passed"; exit 0; }
# Stop before any large write if / is too full or our outputs and caches have grown too large.
use=$(df --output=pcent / | tail -1 | tr -dc 0-9); [ "$use" -le 88 ] || { echo "[t395] / at $use%"; exit 5; }
gb=$(timeout 120 du -sxBG $F 2>/dev/null | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 450 ] || { echo "[t395] footprint ${gb}G"; exit 5; }
mkdir -p $OUT $F/tmp
export HOME=$F/home XDG_CACHE_HOME=$F/home/.cache TMPDIR=$F/tmp TORCH_HOME=$F/home/.cache/torch HF_HOME=$F/home/.cache/huggingface HF_HUB_OFFLINE=1
# Weights must be on local disk, checked readable before submit (never /mnt or other network fs).
export MINIMAX_H3_MODEL_PATH=$F/models/MiniMax-H3
case "$(readlink -f $MINIMAX_H3_MODEL_PATH)" in /mnt/*) echo "[t395] refusing network-fs weights"; exit 4;; esac
[ -e $MINIMAX_H3_MODEL_PATH/READ_OK ] || { echo "[t395] no READ_OK in $MINIMAX_H3_MODEL_PATH"; exit 4; }
unset MINIMAX_H3_TURBO_KEYFRAME MINIMAX_H3_LORA_PATH MINIMAX_H3_TURBO_LORA_PATH
export TT_METAL_CACHE=$F/cache/tt-metal-cache-h3hf TT_DIT_CACHE_DIR=$F/cache/dit-h3hf
mkdir -p $TT_METAL_CACHE $TT_DIT_CACHE_DIR
cd $W || exit 3
source $VENV/bin/activate || exit 3
cp $O/test_t395_base_seed.py $TF || exit 3
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools:$T:$O
K="4x8 and not 4x32 and not WH"
# Ends pytest before the broker's -t.
CMD="timeout --foreground -k 10 ${T395_PY_TIMEOUT:-420} python -u -m pytest -sv -p no:cacheprovider -p t286_skipvaewarm $TF -k '$K'"
echo "[t395] host=$(hostname) commit=$(git -C $W rev-parse HEAD) tag=$TAG seed=${T395_SEED:-unset} steps=${T395_STEPS:-50} job=${TTP_RUNNER_JOB:-} $(date -u '+%F %T') UTC" | tee $OUT/run.log
echo "[t395] cmd: $CMD" | tee -a $OUT/run.log
env | grep -E '^(MINIMAX|TT_|T395)' | sort >> $OUT/run.log
T0=$(date +%s)
eval "$CMD" 2>&1 | tee -a $OUT/run.log; rc=${PIPESTATUS[0]}
echo "[t395] process wall $(( $(date +%s) - T0 )) s" | tee -a $OUT/run.log
mv $HOME/h3_t395_artifacts/t2va_base_*_s${T395_SEED}.mp4 $OUT/ 2>/dev/null
echo "T395_EXIT=$rc" | tee -a $OUT/run.log
[ $rc = 0 ] && touch $OUT/PASS
exit $rc
