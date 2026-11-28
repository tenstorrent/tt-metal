#!/bin/bash
# t893 blx04 broker job (from t875's): 10Eros-Max v1.0 as sulphur serves it, one model load, one clip length;
# 8 forwards and 4 forwards on seeds 0-4, text job (t2v) and image job (fl2v), with Sol on every block and step
# (H3_SOL_ATTN=1, GAP.md's 7.50 s row) or dense (test_t893_drive.py), on the snapshot prep893.sh made of origin/ltx-rt.
#   run893.sh s158 | s243 | d243 | t243
# Output: /home/smarton/fasth3/data/t893/out/<cell>/ (<arm>_s<seed>.mp4, .audio.npy, results.jsonl, done);
# job logs in out/batch-<set>/. Ends itself before 600 s. Disk is checked by device-lint before the submit (#804).
# A rerun resumes after the clips kept.
# Exit 0: every cell of the set is done; 7: out of time or a slow cold start, progress kept; else failed.
set -o pipefail
SET=${1:?set}
# A job already in the queue is given another set here instead of losing its place: a line "<job id> <set>" in
# redirect.txt (message id 1281, 17:50 PST 11-27: the 10 s cells first).
RJOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
RSET=$(awk -v j="$RJOB" '$1 == j {print $2}' "$(dirname "$0")/redirect.txt" 2>/dev/null | tail -1)
[ -n "$RJOB" ] && [ -n "$RSET" ] && { echo "[t893] job $RJOB queued as $SET runs $RSET (redirect.txt)"; SET=$RSET; }
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t893; R=/home/smarton/fasth3/data/t893
W=$R/tree; B=$G/tt-project/worktrees/t764
HEAD_SHA=98bac7b10f3e57d1ab7bf98a7897f5a364b02bc9
LORA=/home/smarton/models/lightx2v-h3-turbo
T0=$(date +%s); END=$((T0 + 570))
LEAN=0; FWD_S=3.0; MODEL=eros
case $SET in
  s158) FRAMES=158; PLAN='f158_t2v_sol=8:0+sol,4:0+sol;f158_fl2v_sol=8:0+sol,4:0+sol;f158_fl2v_dense=8:0,4:0';;
  s243) FRAMES=243; PLAN='f243_t2v_sol=8:0+sol,4:0+sol;f243_fl2v_sol=8:0+sol,4:0+sol';;
  d243) FRAMES=243; PLAN='f243_fl2v_dense=8:0,4:0';;
  t243) FRAMES=243; PLAN='f243_t2v_dense=8:0,4:0';;  # only when #875's dense 10 s text clips are not on disk
  *) echo "[t893] unknown set $SET"; exit 2;;
esac
cells=$(echo "$PLAN" | tr ';' '\n' | sed 's/=.*//')
left_cells() { local c n=0; for c in $cells; do [ -e $R/out/$c/done ] || n=$((n + 1)); done; echo $n; }
gens() { local c n=0; for c in $cells; do [ -f $R/out/$c/results.jsonl ] && n=$((n + $(wc -l < $R/out/$c/results.jsonl))); done; echo $n; }
[ "$(cat $W/COMMIT 2>/dev/null)" = $HEAD_SHA ] || { echo "[t893] $W is not a snapshot of $HEAD_SHA"; exit 3; }
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t893_drive.py
cmp -s $D/test_t893_drive.py $DRV || { echo "[t893] driver in the snapshot is stale: run prep893.sh"; exit 3; }
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "[t893] built tree $B differs from $HEAD_SHA"; exit 3; }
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
KEYS=/home/smarton/fasth3/data/t828/keys
NEED="$NEED $E/vision_tower $KEYS/key_first.png $KEYS/key_last.png"
case $MODEL in
  eros)  # 10Eros-Max v1.0 Turbo, the file sulphur serves, read in place
    export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
    LEAF=$E/comfy_pruned_$(basename $H3_TRANSFORMER_FILE .safetensors)_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln
    NEED="$NEED $H3_TRANSFORMER_FILE";;
  base) LEAF=$E/transformer_resident_adaln;;
  hyperflow) LEAF=$E/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0
    NEED="$NEED $LORA/minimax_h3_hyperflow_8step_v1.0.safetensors";;
  lightx2v) LEAF=$E/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0
    NEED="$NEED $LORA/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors";;
esac
NEED="$NEED $LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json"
for f in $NEED; do [ -r $f ] || { echo "[t893] missing $f"; exit 3; }; done
[ "$(left_cells)" != 0 ] || { echo "[t893] every cell of $SET is done already"; echo "T893_EXIT=0"; exit 0; }
OUT=$R/out/batch-$SET; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T893_PLAN=$PLAN T893_ROOT=$R/out T893_MODEL=$MODEL T893_FRAMES=$FRAMES T893_LORA=$LORA
export T893_KEYS=$KEYS T893_LEAN=$LEAN T893_FWD_S=$FWD_S T893_DEADLINE=$((END - 40)) T893_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
g0=$(gens); left=$((END - $(date +%s)))
echo "[t893] set=$SET plan=$PLAN job=$T893_JOB host=$(hostname) code=$HEAD_SHA build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T893|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t893 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
todo=$(left_cells); g1=$(gens)
echo "[t893] $SET rc=$prc passed=$ok gens $g0 -> $g1 cells left: $todo job_s=$(($(date +%s) - T0))" | tee -a run.log
RC=${prc/#0/6}
if [ $ok = 1 ] && [ "$todo" = 0 ]; then RC=0
elif [ $ok = 1 ]; then RC=7; echo "[t893] out of time, progress kept" | tee -a run.log
# a slow first run on cold kernel caches ends in pytest's timeout: the compiled kernels stay, a rerun goes on
elif [ $(($(date +%s) - T0)) -ge 150 ] && { [ "$prc" = 124 ] || [ "$prc" = 137 ] || grep -qE 'Timeout >[0-9.]+s|\+\+ Timeout \+\+' run.last.log; }; then
  RC=7; echo "[t893] timed out after a long run, caches kept" | tee -a run.log
else
  echo "T893_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
fi
echo "T893_EXIT=$RC"; exit $RC
