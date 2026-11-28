#!/bin/bash
# t821 device job for task #822 on blx04 (through the broker; from t828/run828.sh). Usage:
#   run821.sh <name> <tree> <mode> [expect]
#   <name>  output folder under /home/smarton/fasth3/data/t821/out
#   <tree>  source tree (PYTHONPATH); the build is the t772 worktree's, read-only (same ttnn/tt_metal sources)
#   <mode>  unit   : the Sol pre-pass device tests of <tree>
#           unit2  : those and the one-layer Sol attention test (dense match, serving tau)
#           len    : test_t821_len.py, LightX2V, warm-up with Sol on and two prompt lengths
#           preset : test_t821_len.py, 10Eros-Max v1.0 on H3_SOL_PRESET=10eros-max
#           presethf : test_t821_len.py, HyperFlow on H3_SOL_ATTN=1 alone
#   [expect] after (assert #822's claims) or before (record only)
# Ends itself before the broker's 600 s; results.jsonl keeps every finished unit.
set -uo pipefail
NAME=$1 W=$2 MODE=$3 EXPECT=${4:-before}
START=$(date +%s); END=$((START + 570 - 40))
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t821; R=/home/smarton/fasth3/data/t821
B=$P/worktrees/t772; C=/home/smarton/fasth3/data/t772
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$C/jit
unset H3_SOL_ATTN H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_SOL_PRESET H3_TRANSFORMER_FILE \
  H3_TRANSFORMER_LAYOUT MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP \
  MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS MINIMAX_H3_LORA_PATH \
  MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT MINIMAX_H3_LOWRES_STEPS
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
case $MODE in
  preset)
    export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t828/dit_cache
    export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
    NEED="$H3_TRANSFORMER_FILE $TT_DIT_CACHE_DIR/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln" ;;
  presethf)
    export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t828/dit_cache
    NEED=$TT_DIT_CACHE_DIR/minimax-h3/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0 ;;
  *)
    export TT_DIT_CACHE_DIR=$C/dit_cache/all
    NEED=$TT_DIT_CACHE_DIR/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0 ;;
esac
OUT=$R/out/$NAME; mkdir -p $OUT/home $R/tmp; cd $OUT; export HOME=$OUT/home
[ ! -f results.jsonl ] || mv results.jsonl results.$START.jsonl  # a rerun after a preempt starts its own record
for f in $NEED; do [ -r "$f" ] || [ -d "$f" ] || { echo "[t821] missing $f"; echo "T821_EXIT=3"; exit 3; }; done
JOB=${TT_DEVICE_MCP_JOB_TAG:-}; JOB=${JOB%%-*}
echo "[t821] $NAME mode=$MODE expect=$EXPECT tree=$W ($(git -C $W rev-parse --short HEAD)) job=${JOB:-?} $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
left=$((END - $(date +%s)))
T=$W/models/tt_dit/tests/models/minimax_h3
if [ "$MODE" = unit ]; then
  ARGS=("$T/test_sol_prepass_minimax_h3.py" -k "4x8 and not bench and not tau_scan"); PASS='^=+ [0-9]+ passed'
elif [ "$MODE" = unit2 ]; then
  ARGS=("$T/test_sol_prepass_minimax_h3.py" "$T/test_transformer_minimax_h3.py::test_minimax_h3_attention_sol"
    -k "4x8 and not bench and not tau_scan"); PASS='^=+ [0-9]+ passed'
else
  DRV=$T/test_t821_len.py; cp $D/test_t821_len.py $DRV; trap 'rm -f $DRV' EXIT
  export T821_MODE=$MODE T821_EXPECT=$EXPECT T821_OUT=$OUT T821_DEADLINE=$END
  ARGS=("$DRV" -k test_t821); PASS='^=+ 1 passed'
fi
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "${ARGS[@]}" 2>&1 | tee run.last.log
rc=${PIPESTATUS[0]}
cat run.last.log >> run.log
[ $rc = 0 ] && grep -aqE "$PASS" run.last.log || { [ $rc = 0 ] && rc=1; }
echo "[t821] $NAME done rc=$rc $(TZ=America/Los_Angeles date '+%H:%M:%S PST') after $(( $(date +%s) - START )) s"
echo "T821_EXIT=$rc"
exit $rc
