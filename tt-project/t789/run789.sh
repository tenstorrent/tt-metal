#!/bin/bash
# t789 blx04 broker job: 10Eros-Max, one config per job (test_t789_drive.py), on the t789 tree.
#   run789.sh <eros8|eros4> <frames> <dense|sol> <k> [seeds=3]
# eros8 = 8 forwards, eros4 = 4; sol = H3_SOL_ATTN=1; k = MINIMAX_H3_LOWRES_STEPS (0 leaves it unset: the default).
# Output: /home/smarton/fasth3/data/t789/out/<model>_f<frames>_<arm>_k<k>/ (results.jsonl, run.log, mp4s, done.s<seeds>).
# A rerun resumes: seeds already timed are skipped. Weights load from t648's converted 10Eros cache.
# Ends itself before 600 s (T789_BUDGET 570). Exit 0: done; 7: out of time, progress kept; else failed.
set -o pipefail
MODEL=${1:?model}; FRAMES=${2:?frames}; ARM=${3:?arm}; K=${4:?k}; SEEDS=${5:-3}
R=/home/smarton/fasth3/data/t789; D=/home/smarton/fasth3/tt-metal/tt-project/t789
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t789
T0=$(date +%s); END=$((T0 + ${T789_BUDGET:-570}))
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 85 ] || { echo "[t789] /home at ${use}%"; exit 5; }
gb=$(timeout 120 du -sxBG /home/smarton/fasth3/data | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 700 ] || { echo "[t789] ~/fasth3/data ${gb}G"; exit 5; }
case $MODEL in eros8|eros4) ;; *) echo "[t789] bad model $MODEL"; exit 3;; esac
case $ARM in dense|sol) ;; *) echo "[t789] bad arm $ARM"; exit 3;; esac
case $K in 0|1|2|3|4) ;; *) echo "[t789] bad k $K"; exit 3;; esac
# the tree must hold the code that was built (notes commits may move HEAD)
want=$(cat $D/COMMIT.t789); have=$(git -C $W rev-parse HEAD) || { echo "[t789] no tree at $W"; exit 3; }
git -C $W diff --quiet $want -- models ttnn tt_metal || { echo "[t789] tree code differs from $want (HEAD $have)"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset H3_SOL_ATTN H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS MINIMAX_H3_LOWRES_STEPS \
  MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY \
  MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t648/dit_cache/eros MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
[ "$ARM" = sol ] && export H3_SOL_ATTN=1
[ "$K" != 0 ] && export MINIMAX_H3_LOWRES_STEPS=$K
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $H3_TRANSFORMER_FILE $H3_TRANSFORMER_FILE.sha256ok; do
  [ -r $f ] || { echo "[t789] missing $f"; exit 3; }; done
OUT=$R/out/${MODEL}_f${FRAMES}_${ARM}_k$K; mkdir -p $OUT/home $R/tmp $TT_METAL_CACHE; cd $OUT || exit 3
[ -e done.s$SEEDS ] && { echo "[t789] $MODEL f$FRAMES $ARM k$K: already done"; echo "T789_EXIT=0"; exit 0; }
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t789_drive.py
cp $D/test_t789_drive.py $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t789] model=$MODEL frames=$FRAMES arm=$ARM k=$K seeds=$SEEDS host=$(hostname) commit=$have code=$want $(date -u '+%F %T') UTC" | tee -a run.log
( export HOME=$OUT/home T789_OUT=$OUT T789_MODEL=$MODEL T789_FRAMES=$FRAMES T789_SEEDS=$SEEDS T789_DEADLINE=$((END - 40))
  env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T789|PYTHONPATH)' | sort >> run.log
  timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
    --timeout=$((left - 15)) "$DRV" -k test_t789 2>&1 | tee run.last.log; exit ${PIPESTATUS[0]} ); prc=$?
cat run.last.log >> run.log
echo "[t789] $MODEL f$FRAMES $ARM k$K rc=$prc done=$([ -e done.s$SEEDS ] && echo 1 || echo 0) gens=$(cat results.jsonl 2>/dev/null | wc -l) job_s=$(($(date +%s) - T0))" | tee -a run.log
RC=${prc/#0/6}
if [ -e done.s$SEEDS ] && [ "$prc" = 0 ]; then RC=0
elif [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log; then RC=7; echo "[t789] out of time, progress kept" | tee -a run.log
# a slow first run on cold kernel caches ends in pytest's timeout: the compiled kernels stay, a rerun goes on
elif [ $(($(date +%s) - T0)) -ge 150 ] && { [ "$prc" = 124 ] || [ "$prc" = 137 ] || grep -qE 'Timeout >[0-9.]+s|\+\+ Timeout \+\+' run.last.log; }; then
  RC=7; echo "[t789] timed out after a long run, caches kept" | tee -a run.log
else echo "[t789] $MODEL f$FRAMES $ARM k$K did not pass" | tee -a run.log; fi
echo "T789_EXIT=$RC"; exit $RC
