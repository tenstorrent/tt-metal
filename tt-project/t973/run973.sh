#!/bin/bash
# t973 blx04 broker job (from t962's run962.sh): one model load with warmup=False, then the full-resolution base
# requests, the warm-up loop of the low-res default cells and the first served request of each cell (drive_t973.py).
#   run973.sh <eros|eros10off|hyperflow|hyperflow10> <commit>
# Python comes from the tree snapshot prep973.sh made of <commit> (/home/smarton/fasth3/data/t962/tree-<sha12>); the
# binaries from #889's built tree, whose ttnn and tt_metal equal that commit: no new build. Kernel cache: the one
# t962's jobs filled (same binaries path). Converted weights: /home/smarton/fasth3/data/t962/dit_cache (links).
# Output: /home/smarton/fasth3/data/t962/out/<sha12>/<plan>/ (results.jsonl is appended to); job logs in its batch/.
# Ends itself before 600 s (budget 570). Disk is checked by device-lint before the submit, not here (#804).
# Exit 0: pytest passed (every default cell's first served request that ran compiled and captured nothing).
set -o pipefail
PLAN=${1:?plan}; SHA=${2:?commit}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t962; D=$(cd "$(dirname "$0")" && pwd)
W=$R/tree-${SHA:0:12}; B=$P/worktrees/t889
LORA=/home/smarton/models/lightx2v-h3-turbo
T0=$(date +%s); END=$((T0 + ${T973_BUDGET:-570}))
want=$(cat $W/COMMIT 2>/dev/null)
[ -n "$want" ] && [ "${want:0:${#SHA}}" = "$SHA" ] || { echo "[t973] no tree snapshot of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "[t973] ttnn or tt_metal in $B differ from $want"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_TRANSFORMER_FILE \
  H3_TRANSFORMER_LAYOUT MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP \
  MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS SLURM_JOB_ID \
  H3_VAE_ASSEMBLE_BESIDE_DECODE MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE TT_DIT_HOST_BUFFER_POOL_MB \
  TT_DIT_HOST_BUFFER_SPARES MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT
for v in $(env | sed -n 's/^\(H3_SOL_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$R/dit_cache/minimax-h3
NEED="$B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $E/text_encoder"
NEED="$NEED $E/vae_decoder_t7_h16_w16_pxdenorm $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3"
NEED="$NEED $P/t863/prompts.json $D/drive_t973.py $D/fasth3_ab.py"
case $PLAN in
  eros|eros10off)  # 10Eros-Max beta7_fix1: the file the cell was judged on (sulphur's q7a.safetensors is a rename of it)
    export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
    export H3_TRANSFORMER_LAYOUT=comfy_pruned
    LEAF=$E/comfy_pruned_$(basename $H3_TRANSFORMER_FILE .safetensors)_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln
    NEED="$NEED $H3_TRANSFORMER_FILE";;
  hyperflow|hyperflow10) LEAF=$E/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0
    NEED="$NEED $LORA/minimax_h3_hyperflow_8step_v1.0.safetensors";;
  *) echo "[t973] unknown plan $PLAN"; exit 2;;
esac
# no converted transformer (task #975 removed data/t648/dit_cache on 11-28): the load converts the checkpoint and
# writes the cache, so the entry must be a folder this job can write, not a link into another task's folder
if [ ! -r $LEAF/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json ]; then
  [ -d $LEAF ] && [ ! -L $LEAF ] && [ -w $LEAF ] || { echo "[t973] no converted weights and $LEAF is not a folder of this task"; exit 3; }
  echo "[t973] no converted weights at $LEAF: this job converts the checkpoint and writes them"
fi
for f in $NEED; do [ -r $f ] || { echo "[t973] missing $f"; exit 3; }; done
O=$R/out/${SHA:0:12}/$PLAN
gens() { [ -f $O/results.jsonl ] && wc -l < $O/results.jsonl || echo 0; }
rm -f $O/done $O/stopped
OUT=$O/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T973_ROOT=$O T973_PLAN=$PLAN T973_PROMPTS=$P/t863/prompts.json T973_DIR=$D T973_LORA=$LORA
export T973_DEADLINE=$((END - 40)) T973_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t973_$PLAN.py
cp $D/drive_t973.py $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t973] plan=$PLAN job=$T973_JOB host=$(hostname) code=$want build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T973|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t973 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
echo "[t973] $PLAN rc=$prc passed=$ok gens=$(gens) done=$([ -e $O/done ] && echo yes || echo no) stopped=$([ -e $O/stopped ] && cat $O/stopped || echo no) job_s=$(($(date +%s) - T0))" | tee -a run.log
if [ $ok = 1 ]; then echo "T973_EXIT=0"; exit 0; fi
echo "T973_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T973_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
