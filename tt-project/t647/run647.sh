#!/bin/bash
# t647 blx04 broker job, one cell per job, on the t647 worktree at T647_COMMIT (no timings reported or compared, user #335):
#   repro : test_traced_audio_decode_after_release (bucketed 4x8, MINIMAX_H3_DYNAMIC_LENGTH=0, audio trace on):
#           untraced decode, traced capture, replay, new length, release_traces(), re-capture, replay; audio vs untraced
#   e2e   : the H3 Turbo e2e as #636 ran it (test_turbo_end_to_end 4x8 5s, fl2va 768p, 4-step v1.3 adapter, seed 0), defaults
set -o pipefail
CELL=${1:?repro|e2e}; R=/home/smarton/fasth3/data/t647; W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t647
T0=$(date +%s); END=$((T0 + ${T647_BUDGET:-1200}))  # ends itself well under the broker's 1500 s hard limit
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 85 ] || { echo "[t647] /home at ${use}%"; exit 5; }
gb=$(timeout 120 du -sxBG /home/smarton/fasth3/data | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 700 ] || { echo "[t647] ~/fasth3/data ${gb}G"; exit 5; }
want=$(cat $R/T647_COMMIT); have=$(git -C $W rev-parse HEAD)
[ "$want" = "$have" ] || { echo "[t647] tree at $have, expected $want"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset TT_DIT_CACHE_DIR MINIMAX_H3_WARMUP_SKIP_DECODE_WARM MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DYNAMIC_LENGTH MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
T=$W/models/tt_dit/tests/models/minimax_h3
case $CELL in
  repro) export MINIMAX_H3_DYNAMIC_LENGTH=0
         SEL=$T/test_pipeline_minimax_h3.py; K="test_traced_audio_decode_after_release and 4x8_audio_trace";;
  e2e)   # Job sizing under blx04's 1500 s limit (2026-11-14): converted weights from the turbo weight cache (a hardlinked
         # copy of #648's data/t648/dit_cache/turbo, written by its job 683; DiT code is the same), and the warm skips the VAE
         # canvas warm (48aa8e0d444 keeps the audio length warm, which the audio capture needs). Neither changes the output.
         export TT_DIT_CACHE_DIR=$R/dit_cache/turbo MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
         export MINIMAX_H3_TURBO_LORA_PATH=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
         export MINIMAX_H3_TURBO_KEYFRAME=$R/kf.png MINIMAX_H3_TURBO_TASK=fl2va MINIMAX_H3_TURBO_POINT=768p MINIMAX_H3_TURBO_NFE=4
         SEL=$T/test_pipeline_turbo_minimax_h3.py
         # By -k, not by id: the id's first part is the device arch (NOTSET with no device visible, the arch under the broker).
         K="test_turbo_end_to_end and 4x8 and 5s and not 15s and not 4x8_line and not 4x8_WH and not 4x32";;
  *) echo "[t647] bad cell $CELL"; exit 3;;
esac
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer ${MINIMAX_H3_TURBO_LORA_PATH:-} ${MINIMAX_H3_TURBO_KEYFRAME:-}; do
  [ -r $f ] || { echo "[t647] missing $f"; exit 3; }; done
OUT=$R/out_$CELL; rm -rf $OUT; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
# artifact_dir() writes under ~/h3_turbo_artifacts.
export HOME=$OUT/home
left=$((END - $(date +%s)))
echo "[t647] cell=$CELL host=$(hostname) commit=$have $(date -u '+%F %T') UTC" | tee run.log
env | grep -E '^(MINIMAX|TT_|HF_|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$SEL" -k "$K" 2>&1 | tee -a run.log; prc=${PIPESTATUS[0]}
echo "[t647] cell $CELL rc=$prc" | tee -a run.log
for mp4 in home/h3_turbo_artifacts/*.mp4; do [ -e "$mp4" ] && ffmpeg -loglevel error -y -ss 3 -i "$mp4" -frames:v 1 "${mp4%.mp4}_t3s.png"; done
md5sum home/h3_turbo_artifacts/*.mp4 2>/dev/null | tee -a run.log
if [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.log; then echo "T647_EXIT=0"; exit 0; fi
echo "[t647] cell $CELL did not pass" | tee -a run.log; echo "T647_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
