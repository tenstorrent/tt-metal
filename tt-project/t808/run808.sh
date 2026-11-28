#!/bin/bash
# t808 blx04 broker job: 10Eros-Max (beta7, t648's converted cache), dense, one clip length and forward count per
# job, every arm in one process (test_t808_drive.py), on the t808 tree.
#   run808.sh <frames> <forwards> <arms> [seeds=5] [base seeds=seeds]
# arms: comma list of 0 (default schedule), <k>t (low-res first k forwards, trilinear hand-off, saves the clean
# low-res latent) and <k>u (the learned upscale of that latent, saved as lat/up_<stem>.npy between two jobs).
# Output: /home/smarton/fasth3/data/t808/out/f<frames>_fw<forwards>/ (results.jsonl, run.log, k<arm>/*.mp4,
# done.<arms>); latents in /home/smarton/fasth3/data/t808/lat. A rerun resumes: cells already timed are skipped.
# Ends itself before 600 s (T808_BUDGET 570). Exit 0: done; 7: out of time, progress kept; else failed.
set -o pipefail
FRAMES=${1:?frames}; FW=${2:?forwards}; ARMS=${3:?arms}; SEEDS=${4:-5}; BASE=${5:-$SEEDS}
R=/home/smarton/fasth3/data/t808; D=/home/smarton/fasth3/tt-metal/tt-project/t808
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t808
T0=$(date +%s); END=$((T0 + ${T808_BUDGET:-570}))
echo "$ARMS" | grep -qE '^(0|[1-7][tu])(,(0|[1-7][tu]))*$' || { echo "[t808] bad arms $ARMS"; exit 3; }
# the tree must hold the code that was built (notes commits may move HEAD)
want=$(cat $D/COMMIT.t808); have=$(git -C $W rev-parse HEAD) || { echo "[t808] no tree at $W"; exit 3; }
git -C $W diff --quiet $want -- models ttnn tt_metal || { echo "[t808] tree code differs from $want (HEAD $have)"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset H3_SOL_ATTN H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS MINIMAX_H3_LOWRES_STEPS \
  MINIMAX_H3_LOWRES_SCALE MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP \
  MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t648/dit_cache/eros MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $H3_TRANSFORMER_FILE $H3_TRANSFORMER_FILE.sha256ok; do
  [ -r $f ] || { echo "[t808] missing $f"; exit 3; }; done
OUT=$R/out/f${FRAMES}_fw$FW; MARK=done.${ARMS//,/+}
mkdir -p $OUT/home $R/tmp $R/lat $TT_METAL_CACHE; cd $OUT || exit 3
[ -e $MARK ] && { echo "[t808] f$FRAMES fw$FW $ARMS: already done"; echo "T808_EXIT=0"; exit 0; }
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t808_drive.py
cp $D/test_t808_drive.py $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t808] frames=$FRAMES forwards=$FW arms=$ARMS seeds=$SEEDS base=$BASE host=$(hostname) commit=$have code=$want $(date -u '+%F %T') UTC" | tee -a run.log
( export HOME=$OUT/home T808_OUT=$OUT T808_LAT=$R/lat T808_FRAMES=$FRAMES T808_FORWARDS=$FW T808_ARMS=$ARMS \
    T808_SEEDS=$SEEDS T808_BASE_SEEDS=$BASE T808_DEADLINE=$((END - 40)) T808_JOB=${T808_JOB:-$T0}
  env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T808|PYTHONPATH)' | sort >> run.log
  timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
    --timeout=$((left - 15)) "$DRV" -k test_t808 2>&1 | tee run.last.log; exit ${PIPESTATUS[0]} ); prc=$?
cat run.last.log >> run.log
echo "[t808] f$FRAMES fw$FW $ARMS rc=$prc done=$([ -e $MARK ] && echo 1 || echo 0) gens=$(cat results.jsonl 2>/dev/null | wc -l) job_s=$(($(date +%s) - T0))" | tee -a run.log
RC=${prc/#0/6}
if [ -e $MARK ] && [ "$prc" = 0 ]; then RC=0
elif [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log; then RC=7; echo "[t808] out of time, progress kept" | tee -a run.log
# a slow first run on cold kernel caches ends in pytest's timeout: the compiled kernels stay, a rerun goes on
elif [ $(($(date +%s) - T0)) -ge 150 ] && { [ "$prc" = 124 ] || [ "$prc" = 137 ] || grep -qE 'Timeout >[0-9.]+s|\+\+ Timeout \+\+' run.last.log; }; then
  RC=7; echo "[t808] timed out after a long run, caches kept" | tee -a run.log
else echo "[t808] f$FRAMES fw$FW $ARMS did not pass" | tee -a run.log; fi
echo "T808_EXIT=$RC"; exit $RC
