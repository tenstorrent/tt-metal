#!/bin/bash
# t659 blx04 broker job, one cell per job.
#   flow base : test_t659_flow (ltx-server H3 serve flow, see the driver) on worktrees/t648 at 649f52ce79a (repro, step 4a)
#   flow fixed: the same on worktrees/t659 at T659_COMMIT (step 4b)
#   e2e  fixed: the unmodified test_turbo_end_to_end 4x8 5s on worktrees/t659 at T659_COMMIT (step 4c, job 731's cell)
# Caches as t648's run648.sh: TT_DIT_CACHE_DIR per family (hard-linked from t648's), MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1.
# T659_BUDGET (default 540 s; e2e 840 s): pytest times out and closes the mesh before the broker's -t, by 1200 s at most.
set -o pipefail
CELL=${1:?flow|e2e}; TREE=${2:?base|fixed}; R=/home/smarton/fasth3/data/t659; P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t659
case $TREE in
  base)  W=$P/worktrees/t648; want=649f52ce79ae8f7566fbefd3a10cd4f9d16fba35;;
  fixed) W=$P/worktrees/t659; want=$(cat $R/T659_COMMIT);;
  *) echo "[t659] bad tree $TREE"; exit 3;;
esac
T0=$(date +%s); B=540; [ "$CELL" = e2e ] && B=840; END=$((T0 + ${T659_BUDGET:-$B}))
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 85 ] || { echo "[t659] /home at ${use}%"; exit 5; }
gb=$(timeout 120 du -sxBG /home/smarton/fasth3/data | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 700 ] || { echo "[t659] ~/fasth3/data ${gb}G"; exit 5; }
have=$(git -C $W rev-parse HEAD)
[ "$want" = "$have" ] || { echo "[t659] tree at $have, expected $want"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset TT_DIT_CACHE_DIR MINIMAX_H3_WARMUP_SKIP_DECODE_WARM MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DYNAMIC_LENGTH MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY \
  H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
T=$W/models/tt_dit/tests/models/minimax_h3; DRV=$T/test_t659_flow.py; NEED=
case $CELL in
  flow) export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
        export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 TT_DIT_CACHE_DIR=$R/dit_cache/eros
        NEED="$H3_TRANSFORMER_FILE $H3_TRANSFORMER_FILE.sha256ok"; SEL=$DRV; K=test_t659_flow;;
  e2e)  [ $TREE = fixed ] || { echo "[t659] e2e runs only on the fixed tree"; exit 3; }
        export TT_DIT_CACHE_DIR=$R/dit_cache/turbo
        export MINIMAX_H3_TURBO_LORA_PATH=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
        export MINIMAX_H3_TURBO_KEYFRAME=$R/kf.png MINIMAX_H3_TURBO_TASK=fl2va MINIMAX_H3_TURBO_POINT=768p MINIMAX_H3_TURBO_NFE=4
        NEED="$MINIMAX_H3_TURBO_LORA_PATH $MINIMAX_H3_TURBO_KEYFRAME"; SEL=$T/test_pipeline_turbo_minimax_h3.py
        # By -k, not by id: the id's first part is the device arch (NOTSET with no device visible, the arch under the broker).
        K="test_turbo_end_to_end and 4x8 and 5s and not 15s and not 4x8_line and not 4x8_WH and not 4x32";;
  *) echo "[t659] bad cell $CELL"; exit 3;;
esac
export MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1; mkdir -p $TT_DIT_CACHE_DIR
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $NEED; do
  [ -r $f ] || { echo "[t659] missing $f"; exit 3; }; done
OUT=$R/out_${CELL}_$TREE; rm -rf $OUT; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T659_OUT=$OUT/mp4
if [ "$SEL" = "$DRV" ]; then cp $D/test_t659_flow.py $DRV; trap 'rm -f $DRV' EXIT; fi
left=$((END - $(date +%s)))
echo "[t659] cell=$CELL tree=$TREE host=$(hostname) commit=$have $(date -u '+%F %T') UTC" | tee run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T659|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$SEL" -k "$K" 2>&1 | tee -a run.log; prc=${PIPESTATUS[0]}
echo "[t659] cell $CELL tree $TREE rc=$prc" | tee -a run.log
for mp4 in mp4/*.mp4 home/h3_turbo_artifacts/*.mp4; do
  [ -e "$mp4" ] || continue
  ffmpeg -loglevel error -y -ss 3 -i "$mp4" -frames:v 1 "${mp4%.mp4}_t3s.png"
  echo "[t659] streams $mp4: $(ffprobe -v error -show_entries stream=codec_type -of csv=p=0 "$mp4" | tr '\n' ' ')" | tee -a run.log
done
md5sum mp4/*.mp4 home/h3_turbo_artifacts/*.mp4 2>/dev/null | tee -a run.log
grep -q "is not prepared" run.log && echo "[t659] REPRO: audio CCL buffer not prepared" | tee -a run.log
if [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.log \
   && grep -q "streams .*audio" run.log; then echo "T659_EXIT=0"; exit 0; fi
echo "[t659] cell $CELL tree $TREE did not pass" | tee -a run.log; echo "T659_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
