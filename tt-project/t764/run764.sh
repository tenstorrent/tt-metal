#!/bin/bash
# t764 blx04 broker job: 10Eros-Max dense vs Sol-Attn at one length on one tree (test_t764_drive.py).
#   run764.sh <before|after> <frames> [sweep[:<arms>]]
#   sweep: eager Sol gens only, one per tau arm (default sol@1.0,sol@100,sol@2,sol@0,sol@-100), no timed gens;
#          dumps Q/K with the masks of the first arm's layers under $R/masks/f<frames>/ (output dir gets _sweep)
#   before = worktrees/t764b (ltx-rt + sulphur's H3_SOL_ATTN hookup a6ef90e12b8e)
#   after  = worktrees/t764  (before + sparse ring load balancing #65585 and its kernel prerequisites #66708, #66767)
# Weights load from t648's converted 10Eros cache (TT_DIT_CACHE_DIR); a job ends before 600 s (T764_BUDGET 570).
set -o pipefail
TREE=${1:?before|after}; FRAMES=${2:?frames}; MODE=${3:-}; R=/home/smarton/fasth3/data/t764; D=/home/smarton/fasth3/tt-metal/tt-project/t764
case $TREE in before) W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t764b;; after) W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t764;;
  *) echo "[t764] bad tree $TREE"; exit 3;; esac
T0=$(date +%s); END=$((T0 + ${T764_BUDGET:-570}))
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 93 ] || { echo "[t764] /home at ${use}%"; exit 5; }
gb=$(timeout 120 du -sxBG /home/smarton/fasth3/data | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 800 ] || { echo "[t764] ~/fasth3/data ${gb}G"; exit 5; }
want=$(cat $D/COMMIT.$(basename $W)); have=$(git -C $W rev-parse HEAD)
[ "$want" = "$have" ] || { echo "[t764] tree at $have, expected $want"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit_$TREE
unset H3_SOL_ATTN H3_SOL_TAU MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY \
  MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t648/dit_cache/eros MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export T764_FRAMES=$FRAMES T764_REPS=${T764_REPS:-2} T764_ARMS=${T764_ARMS:-dense,sol}
export T764_MASK_DIR=$R/masks/f$FRAMES T764_DEADLINE=$((END - 45))
case "$MODE" in
  "") ;;
  sweep*) a=${MODE#sweep}; a=${a#:}
    export T764_ARMS=${a:-sol@1.0,sol@100,sol@2,sol@0,sol@-100} T764_REPS=0 T764_DUMP_QK=${T764_DUMP_QK:-1} LTX_TRACED=0
    T764_TAG=sweep_$(echo "$T764_ARMS" | tr -c 'a-z0-9.\n-' '_');;
  *) echo "[t764] bad mode $MODE"; exit 3;; esac
T=$W/models/tt_dit/tests/models/minimax_h3; DRV=$T/test_t764_drive.py
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $H3_TRANSFORMER_FILE $H3_TRANSFORMER_FILE.sha256ok; do
  [ -r $f ] || { echo "[t764] missing $f"; exit 3; }; done
OUT=$R/out_${TREE}_f$FRAMES${T764_TAG:+_$T764_TAG}; rm -rf $OUT; mkdir -p $OUT/home $R/tmp $TT_METAL_CACHE; cd $OUT || exit 3
export HOME=$OUT/home T764_OUT=$OUT/mp4
cp $D/test_t764_drive.py $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t764] tree=$TREE frames=$FRAMES arms=$T764_ARMS host=$(hostname) commit=$have $(date -u '+%F %T') UTC" | tee run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T764|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t764_eros 2>&1 | tee -a run.log; prc=${PIPESTATUS[0]}
echo "[t764] tree $TREE frames $FRAMES rc=$prc" | tee -a run.log
for mp4 in mp4/*.mp4; do [ -e "$mp4" ] && ffmpeg -loglevel error -y -ss 3 -i "$mp4" -frames:v 1 "${mp4%.mp4}_t3s.png"; done
md5sum mp4/*.mp4 2>/dev/null | tee -a run.log
if [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.log; then echo "T764_EXIT=0"; exit 0; fi
echo "[t764] tree $TREE frames $FRAMES did not pass" | tee -a run.log; echo "T764_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
