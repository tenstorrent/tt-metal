#!/bin/bash
# t925 blx04 broker job (from t875's): 10Eros-Max v1.0 Turbo as sulphur serves it (dense), one model load, 10 s
# 1344x768 clips at 8 and 4 forwards with host timestamps around the pipeline's calls (test_t925_drive.py), on the
# snapshot prep925.sh made of origin/ltx-rt. No clip is exported. A rerun resumes after the timed clips kept.
#   run925.sh time
#   run925.sh reuse    the prompt-reuse cut (task branch commit CUT_SHA, Python only) against the encoder on every clip
# Output: /home/smarton/fasth3/data/t925/out/<cell>/ (results.jsonl, done); job logs in out/batch-<set>/.
# Ends itself before 600 s. Disk is checked by device-lint before the submit (#804).
# Exit 0: every cell of the set is done; 7: out of time or a slow cold start, progress kept; else failed.
set -o pipefail
SET=${1:?set}
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t925; R=/home/smarton/fasth3/data/t925
W=$R/tree; B=$G/tt-project/worktrees/t764
HEAD_SHA=006e48b30d37628099290cab727142536ebf1302; CODE=$HEAD_SHA
CUT_SHA=58f6b2dceecd0de12bf7d8e429a9dd10af8dc8ca
T0=$(date +%s); END=$((T0 + 570))
case $SET in
  time) PLAN='c8=8:0,8:0+probe;c4=4:0,4:0+probe,4:0+new;switch=8:0,4:0,8:0,4:0,6:0,8:0,4:0,6:0;more=4:0+sol,4:2@2/3';;
  # per arm one untimed clip, then 4 of one seed: with +reuse the first of them keeps the rows, the next 3 upload them
  reuse) PLAN='reuse=4:0,4:0+reuse'; W=$R/tree-reuse; CODE=$CUT_SHA; export T925_SEEDS=0,0,0,0;;
  *) echo "[t925] unknown set $SET"; exit 2;;
esac
cells=$(echo "$PLAN" | tr ';' '\n' | sed 's/=.*//')
left_cells() { local c n=0; for c in $cells; do [ -e $R/out/$c/done ] || n=$((n + 1)); done; echo $n; }
gens() { local c n=0; for c in $cells; do [ -f $R/out/$c/results.jsonl ] && n=$((n + $(wc -l < $R/out/$c/results.jsonl))); done; echo $n; }
[ "$(cat $W/COMMIT 2>/dev/null)" = $CODE ] || { echo "[t925] $W is not a snapshot of $CODE"; exit 3; }
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t925_drive.py
cmp -s $D/test_t925_drive.py $DRV || { echo "[t925] driver in the snapshot is stale: run prep925.sh"; exit 3; }
git -C $B diff --quiet $HEAD_SHA -- ttnn tt_metal || { echo "[t925] built tree $B differs from $HEAD_SHA"; exit 3; }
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
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
# 10Eros-Max v1.0 Turbo, the file sulphur serves, read in place
export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
E=$R/dit_cache/minimax-h3
LEAF=$E/comfy_pruned_$(basename $H3_TRANSFORMER_FILE .safetensors)_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln
CASES=/home/smarton/fasth3/data/t769/cases/cases.json
NEED="$B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $E/text_encoder"
NEED="$NEED $E/vae_decoder_t7_h16_w16_pxdenorm $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3"
NEED="$NEED $H3_TRANSFORMER_FILE $LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json $CASES"
for f in $NEED; do [ -r $f ] || { echo "[t925] missing $f"; exit 3; }; done
[ "$(left_cells)" != 0 ] || { echo "[t925] every cell of $SET is done already"; echo "T925_EXIT=0"; exit 0; }
OUT=$R/out/batch-$SET; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T925_PLAN=$PLAN T925_ROOT=$R/out T925_CASES=$CASES
export T925_DEADLINE=$((END - 40)) T925_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
g0=$(gens); left=$((END - $(date +%s)))
echo "[t925] set=$SET plan=$PLAN job=$T925_JOB host=$(hostname) code=$CODE build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|T925|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t925 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
todo=$(left_cells); g1=$(gens)
echo "[t925] $SET rc=$prc passed=$ok gens $g0 -> $g1 cells left: $todo job_s=$(($(date +%s) - T0))" | tee -a run.log
RC=${prc/#0/6}
if [ $ok = 1 ] && [ "$todo" = 0 ]; then RC=0
elif [ $ok = 1 ]; then RC=7; echo "[t925] out of time, progress kept" | tee -a run.log
# a slow first run on cold kernel caches ends in pytest's timeout: the compiled kernels stay, a rerun goes on
elif [ $(($(date +%s) - T0)) -ge 150 ] && { [ "$prc" = 124 ] || [ "$prc" = 137 ] || grep -qE 'Timeout >[0-9.]+s|\+\+ Timeout \+\+' run.last.log; }; then
  RC=7; echo "[t925] timed out after a long run, caches kept" | tee -a run.log
else
  echo "T925_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
fi
echo "T925_EXIT=$RC"; exit $RC
