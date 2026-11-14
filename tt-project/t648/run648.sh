#!/bin/bash
# t648 blx04 broker job, one cell and arm per job, on the t648 worktree at T648_COMMIT.
#   turbo <on|off>: test_t648_turbo (test_turbo_end_to_end's fl2va 768p Turbo request), seeds T648_SEEDS in one pipeline
#   eros  <on|off>: test_t648_eros (sulphur's 10Eros H3 serve: t2va 124f 768x1344, 9 steps, bucketed), seeds T648_SEEDS
#   repro on      : #647's test_traced_audio_decode_after_release (release_traces + re-capture), AdaLN tables on
#   release on    : eros pipeline, tables on: gen, release_traces(), same gen again; must match (h3-release-trace cell)
#   e2e   on      : the unmodified test_turbo_end_to_end 4x8 5s with the final defaults (step 4)
# Arm off sets MINIMAX_H3_ADALN_PRECOMPUTE=0; on leaves the default and sets it to 1.
# Optional PART (a|b) splits a cell's seeds over two jobs (a: seed 0, b: seeds 1,2; out_<cell>_<arm>_<part>), so every
# job ends under ~1200 s: blx04's broker kills any job at its hard limit MAX_TIMEOUT_SEC 1500 s (jobs 637, 649).
# Job sizing (job 637's log): model load+convert ~9 min, VAE canvas warm 3:49, audio length warm ~11 min. So:
#   TT_DIT_CACHE_DIR=$R/dit_cache/<family> (turbo cells and e2e share one, eros its own): later jobs load converted
#     weights from it (sulphur serves the same way). The AdaLN tables are runtime buffers, not Parameters, so on and off
#     load identical weights and share the cache.
#   MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1: warmup skips the decode canvas/length warms, which only compile programs;
#     the real request compiles its own decode on demand. Same in both arms, so the on/off comparison is unchanged.
#   T648_BUDGET 1380 s: pytest times out (and closes the mesh) before the broker's 1500 s kill.
set -o pipefail
CELL=${1:?turbo|eros|repro|e2e}; ARM=${2:?on|off}; PART=${3:-}; R=/home/smarton/fasth3/data/t648; W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t648
D=/home/smarton/fasth3/tt-metal/tt-project/t648
T0=$(date +%s); END=$((T0 + ${T648_BUDGET:-1380}))
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 85 ] || { echo "[t648] /home at ${use}%"; exit 5; }
gb=$(timeout 120 du -sxBG /home/smarton/fasth3/data | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 700 ] || { echo "[t648] ~/fasth3/data ${gb}G"; exit 5; }
want=$(cat $R/T648_COMMIT); have=$(git -C $W rev-parse HEAD)
[ "$want" = "$have" ] || { echo "[t648] tree at $have, expected $want"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset TT_DIT_CACHE_DIR MINIMAX_H3_WARMUP_SKIP_DECODE_WARM MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DYNAMIC_LENGTH MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY \
  H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS
case $ARM in on) export MINIMAX_H3_ADALN_PRECOMPUTE=1;; off) export MINIMAX_H3_ADALN_PRECOMPUTE=0;; *) echo "[t648] bad arm $ARM"; exit 3;; esac
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 T648_SEEDS=${T648_SEEDS:-0,1,2}
case $PART in a) T648_SEEDS=0;; b) T648_SEEDS=1,2;; "") ;; *) echo "[t648] bad part $PART"; exit 3;; esac
case $CELL in turbo|e2e) FAM=turbo;; release) FAM=eros;; *) FAM=$CELL;; esac
export TT_DIT_CACHE_DIR=$R/dit_cache/$FAM MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1; mkdir -p $TT_DIT_CACHE_DIR
T=$W/models/tt_dit/tests/models/minimax_h3; DRV=$T/test_t648_drive.py; NEED=
turbo_env() {
  export MINIMAX_H3_TURBO_LORA_PATH=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
  export MINIMAX_H3_TURBO_KEYFRAME=$R/kf.png MINIMAX_H3_TURBO_TASK=fl2va MINIMAX_H3_TURBO_POINT=768p MINIMAX_H3_TURBO_NFE=4
  NEED="$MINIMAX_H3_TURBO_LORA_PATH $MINIMAX_H3_TURBO_KEYFRAME"
}
case $CELL in
  turbo) turbo_env; SEL=$DRV; K=test_t648_turbo;;
  eros)  export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
         export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
         NEED="$H3_TRANSFORMER_FILE /home/smarton/models/10eros-max/.sha256ok"; SEL=$DRV; K=test_t648_eros;;
  release) [ $ARM = on ] || { echo "[t648] release runs only on"; exit 3; }
         export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
         export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 T648_SEEDS=0
         NEED="$H3_TRANSFORMER_FILE /home/smarton/models/10eros-max/.sha256ok"; SEL=$DRV; K=test_t648_release;;
  repro) [ $ARM = on ] || { echo "[t648] repro runs only on"; exit 3; }
         export MINIMAX_H3_DYNAMIC_LENGTH=0
         SEL=$T/test_pipeline_minimax_h3.py; K="test_traced_audio_decode_after_release and 4x8_audio_trace";;
  e2e)   turbo_env; SEL=$T/test_pipeline_turbo_minimax_h3.py
         # By -k, not by id: the id's first part is the device arch (NOTSET with no device visible, the arch under the broker).
         K="test_turbo_end_to_end and 4x8 and 5s and not 15s and not 4x8_line and not 4x8_WH and not 4x32";;
  *) echo "[t648] bad cell $CELL"; exit 3;;
esac
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $NEED; do
  [ -r $f ] || { echo "[t648] missing $f"; exit 3; }; done
OUT=$R/out_${CELL}_$ARM${PART:+_$PART}; rm -rf $OUT; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T648_OUT=$OUT/mp4
if [ "$SEL" = "$DRV" ]; then cp $D/test_t648_drive.py $DRV; trap 'rm -f $DRV' EXIT; fi
left=$((END - $(date +%s)))
echo "[t648] cell=$CELL arm=$ARM part=${PART:-all} seeds=$T648_SEEDS host=$(hostname) commit=$have $(date -u '+%F %T') UTC" | tee run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T648|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$SEL" -k "$K" 2>&1 | tee -a run.log; prc=${PIPESTATUS[0]}
echo "[t648] cell $CELL arm $ARM rc=$prc" | tee -a run.log
for mp4 in mp4/*.mp4 home/h3_turbo_artifacts/*.mp4; do [ -e "$mp4" ] && ffmpeg -loglevel error -y -ss 3 -i "$mp4" -frames:v 1 "${mp4%.mp4}_t3s.png"; done
md5sum mp4/*.mp4 home/h3_turbo_artifacts/*.mp4 2>/dev/null | tee -a run.log
if [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.log; then echo "T648_EXIT=0"; exit 0; fi
echo "[t648] cell $CELL arm $ARM did not pass" | tee -a run.log; echo "T648_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
