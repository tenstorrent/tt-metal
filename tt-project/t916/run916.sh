#!/bin/bash
# t916 blx04 broker job, batched: one model load, LightX2V (base H3 + the LightX2V 4-step LoRA, video shift 6) on
# the task's code commit, Sol by default, both ring attention matmul fidelities as blocks in one process (LoFi is
# the default under test; drive_t916.py sets MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 for the HiFi2 blocks), 6 s and
# 10 s, text and image jobs. A rerun resumes after the timed clips kept.
#   run916.sh <commit> [seeds=0,1] [tag=tip] [tasks=t2v,fl2v] [image job stages=2,2] [arms=lofi,hifi]
# Arm `dense` (chain916e, tag ref): Sol off and HiFi2, the dense full-resolution steps the background-stability
# sheet compares against; clips in out/dense/f<frames>/<tag>/.
# Python comes from the snapshot prep916.sh made of <commit>; the binaries from #941's built worktree, whose ttnn
# and tt_metal equal that commit: no new build. Kernel cache: the task's own, data/t916/jit (jitseed916.sh seeds it from
# the caches this build wrote for other tasks; #772's was deleted). Converted weights: links to #772's. Output:
# /home/smarton/fasth3/data/t916/out/tip/ (records) and
# out/<hifi|lofi>/f<frames>/tip/ (clips). Ends itself before 600 s (T916_BUDGET 570). Disk is checked by
# device-lint before the submit, not here (#804).
# Exit 0: pytest passed (clips may be left: the done marker says whether all ran); else failed.
set -o pipefail
SHA=${1:?commit}; SEEDS=${2:-0,1}; TAG=${3:-tip}; TASKS=${4:-t2v,fl2v}; FL=${5:-2,2}; FIDS=${6:-lofi,hifi}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t916; D=$P/t916
W=$R/tree-${SHA:0:12}; B=$P/worktrees/t941
T0=$(date +%s); END=$((T0 + ${T916_BUDGET:-570}))
want=$(cat $W/COMMIT 2>/dev/null)
[ -n "$want" ] && [ "${want:0:${#SHA}}" = "$SHA" ] || { echo "[t916] no tree snapshot of $SHA at $W: run prep916.sh"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "[t916] ttnn or tt_metal in $B differ from $want"; exit 3; }
git -C $B diff --quiet "$(cat $P/t941/COMMIT.t941)" -- ttnn tt_metal || { echo "[t916] $B is not built at its sources"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT
for v in $(env | sed -n 's/^\(H3_SOL_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$R/dit_cache/minimax-h3
export T916_LORA=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
NEED="$T916_LORA $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer"
NEED="$NEED $E/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json"
NEED="$NEED $E/text_encoder $E/vae_decoder_t7_h16_w16_pxdenorm $E/vision_tower $R/keys/key_first.png $R/keys/key_last.png"
NEED="$NEED $D/drive_t916.py $D/fasth3_ab.py"
for f in $NEED; do [ -r $f ] || { echo "[t916] missing $f"; exit 3; }; done
O=$R/out/$TAG
gens() { [ -f $O/results.jsonl ] && wc -l < $O/results.jsonl || echo 0; }
[ ! -e $O/done ] || { echo "[t916] done already"; echo "T916_EXIT=0"; exit 0; }
OUT=$O/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T916_ROOT=$O T916_SEEDS=$SEEDS T916_KEYS=$R/keys T916_TAG=$TAG T916_TASKS=$TASKS T916_FL2V_STAGES=$FL T916_FIDS=$FIDS
export T916_DIR=$D T916_DEADLINE=$((END - 40)) T916_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it.
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t916_tip.py
cp $D/drive_t916.py $DRV; trap 'rm -f $DRV' EXIT
g0=$(gens); left=$((END - $(date +%s)))
echo "[t916] seeds=$SEEDS tag=$TAG tasks=$TASKS image-stages=$FL job=$T916_JOB host=$(hostname) code=$want build=$B $(TZ=America/Los_Angeles date '+%F %T') PST" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T916|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t916 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
g1=$(gens)
echo "[t916] rc=$prc passed=$ok gens $g0 -> $g1 done=$([ -e $O/done ] && echo yes || echo no)" | tee -a run.log
# a passed pytest with clips left is a clean end (out of time)
if [ $ok = 1 ]; then echo "T916_EXIT=0"; exit 0; fi
echo "T916_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T916_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
