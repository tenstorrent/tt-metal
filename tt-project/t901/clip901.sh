#!/bin/bash
# t901 blx04 broker job (no profiler): clip-level A/B of the plan cache on the 10 s clip (drive_t901.py: held, cache,
# sol), on this task's own build and JIT cache. Modelled on t890/run890.sh. The job ends itself before 600 s; clips go
# to $R/clip/results.jsonl; exit 75 while clips are left (a later job resumes), 0 once $R/clip/done exists.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t901; D=$(cd "$(dirname "$0")" && pwd)
W=$P/worktrees/t901   # this task's built tree: host libraries, kernels, model code
END=$(( $(date +%s) + 570 ))
git -C $W diff --quiet HEAD -- models ttnn tt_metal || { echo "[t901] uncommitted changes in $W"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W TT_METAL_RUNTIME_ROOT=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1
export TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$R/jit
unset CI TT_METAL_DEVICE_PROFILER TT_METAL_PROFILER_DIR TT_METAL_WATCHER \
  H3_SOL_ATTN H3_SOL_HOLD H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS \
  H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$R/dit_cache/minimax-h3
export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
LEAF=$E/comfy_pruned_$(basename $H3_TRANSFORMER_FILE .safetensors)_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
NEED="$H3_TRANSFORMER_FILE $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer"
NEED="$NEED $LEAF/cache_dict.json $E/text_encoder $E/vae_decoder_t7_h16_w16_pxdenorm $P/t863/prompts.json"
NEED="$NEED $D/drive_t901.py $D/fasth3_ab.py"
for f in $NEED; do [ -r $f ] || { echo "[t901] missing $f"; exit 3; }; done
O=$R/clip
gens() { [ -f $O/results.jsonl ] && wc -l < $O/results.jsonl || echo 0; }
[ ! -e $O/done ] || { echo "[t901] clip A/B done already"; exit 0; }
OUT=$O/batch; mkdir -p $OUT/home $R/tmp $R/jit; cd $OUT || exit 3
JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}; JOB=${JOB:-${TT_JOB_ID:-$$}}
export HOME=$OUT/home T901_ROOT=$O T901_PROMPTS=$P/t863/prompts.json T901_DIR=$D T901_DEADLINE=$((END - 40)) T901_JOB=$JOB
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t901.py
cp $D/drive_t901.py $DRV; trap 'rm -f $DRV' EXIT
trap 'exit 143' TERM INT
g0=$(gens); left=$((END - $(date +%s)))
echo "[t901] clip job=$JOB host=$(hostname -s) head=$(git -C $W rev-parse --short HEAD) $(date -u '+%F %T') UTC load=$(cut -d' ' -f1-3 /proc/loadavg)" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T901|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t901_clip 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
echo "[t901] clip rc=$prc passed=$ok gens $g0 -> $(gens) done=$([ -e $O/done ] && echo yes || echo no)" | tee -a run.log
if [ -e $O/done ]; then echo "T901_CLIP_EXIT=0"; exit 0; fi
if [ $ok = 1 ]; then echo "T901_CLIP_LEFT"; exit 75; fi
echo "T901_CLIP_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
exit ${prc/#0/6}
