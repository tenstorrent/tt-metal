#!/bin/bash
# t908 blx04 broker job, batched (from t880's run880.sh and t828's run828.sh): one model load, one clip length,
# HyperFlow (base H3 + the HyperFlow 8-step LoRA, shifts 12 and 3, as sulphur serves it) with dense and two Sol
# arms as blocks, text and image jobs (drive_t908.py). A rerun resumes after the timed clips kept.
#   run908.sh <frames: 158 or 243> [seeds=0,1] [jobs=t2v,fl2v] [arms=dense,hf3,em] [out=f<frames>]
# Python comes from the snapshot prep908.sh made (the head of #880's branch); the binaries from #772's built tree,
# whose ttnn and tt_metal equal that commit: no new build. Kernel cache: #772's. Converted weights: links to #828's.
# Output: /home/smarton/fasth3/data/t908/out/f<frames>/. Ends itself before 600 s (T908_BUDGET 570). Disk is
# checked by device-lint before the submit, not here (#804).
# Exit 0: pytest passed (clips may be left: the chain reads the done marker and submits it again); else failed.
set -o pipefail
FRAMES=${1:?frames}; SEEDS=${2:-0,1}; KEY=${5:-f$FRAMES}
export T908_TASKS=${3:-t2v,fl2v} T908_ARMS=${4:-dense,hf3,em}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t908; C=/home/smarton/fasth3/data/t772; D=$P/t908
W=$R/tree; B=$P/worktrees/t772
T0=$(date +%s); END=$((T0 + ${T908_BUDGET:-570}))
want=$(cat $W/COMMIT 2>/dev/null) || { echo "[t908] no snapshot in $W: run prep908.sh"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "[t908] ttnn or tt_metal in $B differ from $want"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$C/jit
unset H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT
for v in $(env | sed -n 's/^\(H3_SOL_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$R/dit_cache/minimax-h3
export T908_LORA=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
NEED="$T908_LORA $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer"
NEED="$NEED $E/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json"
NEED="$NEED $E/text_encoder $E/vae_decoder_t7_h16_w16_pxdenorm $E/vision_tower $R/keys/key_first.png $R/keys/key_last.png"
NEED="$NEED $D/drive_t908.py $D/fasth3_ab.py"
for f in $NEED; do [ -r $f ] || { echo "[t908] missing $f"; exit 3; }; done
O=$R/out/$KEY
gens() { [ -f $O/results.jsonl ] && wc -l < $O/results.jsonl || echo 0; }
[ ! -e $O/done ] || { echo "[t908] $KEY is done already"; echo "T908_EXIT=0"; exit 0; }
OUT=$O/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T908_FRAMES=$FRAMES T908_ROOT=$O T908_SEEDS=$SEEDS T908_KEYS=$R/keys
export T908_DIR=$D T908_DEADLINE=$((END - 40)) T908_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t908.py
cp $D/drive_t908.py $DRV; trap 'rm -f $DRV' EXIT
g0=$(gens); left=$((END - $(date +%s)))
echo "[t908] $KEY frames=$FRAMES seeds=$SEEDS jobs=$T908_TASKS arms=$T908_ARMS job=$T908_JOB host=$(hostname) code=$want build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T908|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t908 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
g1=$(gens)
echo "[t908] $KEY rc=$prc passed=$ok gens $g0 -> $g1 done=$([ -e $O/done ] && echo yes || echo no)" | tee -a run.log
# a passed pytest with clips left is a clean end (out of time): the chain reads the done marker and submits again
if [ $ok = 1 ]; then echo "T908_EXIT=0"; exit 0; fi
echo "T908_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T908_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
