#!/bin/bash
# t884 blx04 broker job (from t875's): one cell = one H3 model, one clip length, one model load, dense (no Sol
# switch), on the snapshot prep884.sh made of the task head. Three arms on seeds 0,1 (test_t884_drive.py):
# default (no low-res variable set), off (MINIMAX_H3_LOWRES_STEPS=0), explicit (2 at 2/3: the judged setting).
#   run884.sh eros158 | hyperflow158 | hyperflow243
# Output: /home/smarton/fasth3/data/t884/out/<cell>/ (<arm>_s<seed>.mp4, .audio.npy, results.jsonl, done);
# job logs in out/batch-<cell>/. Ends itself before 600 s. Disk is checked by device-lint before the submit (#804).
# Exit 0: the cell is done; 7: out of time or a slow cold start, progress kept; else failed.
set -o pipefail
CELL=${1:?cell}
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t884; R=/home/smarton/fasth3/data/t884
W=$R/tree; B=$G/tt-project/worktrees/t764
HEAD_SHA=986a8c969212fb32888b43e56e5c0314bf09cdcd
LORA=/home/smarton/models/lightx2v-h3-turbo
T0=$(date +%s); END=$((T0 + 570))
case $CELL in
  eros158) MODEL=eros; FRAMES=158; FORWARDS=4;;
  hyperflow158) MODEL=hyperflow; FRAMES=158; FORWARDS=8;;
  hyperflow243) MODEL=hyperflow; FRAMES=243; FORWARDS=8;;
  *) echo "[t884] unknown cell $CELL"; exit 2;;
esac
gens() { [ -f $R/out/$CELL/results.jsonl ] && wc -l < $R/out/$CELL/results.jsonl || echo 0; }
[ "$(cat $W/COMMIT 2>/dev/null)" = $HEAD_SHA ] || { echo "[t884] $W is not a snapshot of $HEAD_SHA"; exit 3; }
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t884_drive.py
cmp -s $D/test_t884_drive.py $DRV || { echo "[t884] driver in the snapshot is stale: run prep884.sh"; exit 3; }
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "[t884] built tree $B differs from $HEAD_SHA"; exit 3; }
source $G/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset H3_SOL_ATTN H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT \
  MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY \
  MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS SLURM_JOB_ID H3_VAE_ASSEMBLE_BESIDE_DECODE \
  MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE TT_DIT_HOST_BUFFER_POOL_MB TT_DIT_HOST_BUFFER_SPARES \
  MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT
for v in $(env | sed -n 's/^\(H3_SOL_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$R/dit_cache/minimax-h3
NEED="$B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $E/text_encoder"
NEED="$NEED $E/vae_decoder_t7_h16_w16_pxdenorm $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3"
case $MODEL in
  eros)  # 10Eros-Max beta7_fix1: the file #832's clips were judged on (sulphur's q7a.safetensors is a rename of it)
    export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
    export H3_TRANSFORMER_LAYOUT=comfy_pruned
    LEAF=$E/comfy_pruned_$(basename $H3_TRANSFORMER_FILE .safetensors)_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln
    NEED="$NEED $H3_TRANSFORMER_FILE";;
  hyperflow) LEAF=$E/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0
    NEED="$NEED $LORA/minimax_h3_hyperflow_8step_v1.0.safetensors";;
esac
NEED="$NEED $LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json"
for f in $NEED; do [ -r $f ] || { echo "[t884] missing $f"; exit 3; }; done
[ ! -e $R/out/$CELL/done ] || { echo "[t884] $CELL is done already"; echo "T884_EXIT=0"; exit 0; }
OUT=$R/out/batch-$CELL; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T884_ROOT=$R/out T884_CELL=$CELL T884_MODEL=$MODEL T884_FRAMES=$FRAMES T884_FORWARDS=$FORWARDS
export T884_LORA=$LORA T884_DEADLINE=$((END - 40)) T884_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
g0=$(gens); left=$((END - $(date +%s)))
echo "[t884] cell=$CELL job=$T884_JOB host=$(hostname) code=$HEAD_SHA build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T884|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t884 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
g1=$(gens); todo=1; [ ! -e $R/out/$CELL/done ] || todo=0
echo "[t884] $CELL rc=$prc passed=$ok gens $g0 -> $g1 left: $todo job_s=$(($(date +%s) - T0))" | tee -a run.log
RC=${prc/#0/6}
if [ $ok = 1 ] && [ "$todo" = 0 ]; then RC=0
elif [ $ok = 1 ]; then RC=7; echo "[t884] out of time, progress kept" | tee -a run.log
# a slow first run on cold kernel caches ends in pytest's timeout: the compiled kernels stay, a rerun goes on
elif [ $(($(date +%s) - T0)) -ge 150 ] && { [ "$prc" = 124 ] || [ "$prc" = 137 ] || grep -qE 'Timeout >[0-9.]+s|\+\+ Timeout \+\+' run.last.log; }; then
  RC=7; echo "[t884] timed out after a long run, caches kept" | tee -a run.log
else
  echo "T884_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
fi
echo "T884_EXIT=$RC"; exit $RC
