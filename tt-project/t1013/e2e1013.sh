#!/bin/bash
# t1013 e2e blx04 broker job on the candidate commit's own code (from t932's e2e932.sh): one model load of
# 10Eros-Max v1.0 Non-Turbo as sulphur serves it (/home/sulphur/models/v1/v1n.safetensors, read in place; 50 steps,
# bucketed, untraced, dense ladder), then each clip of the part's plan once (drive1013e.py): arm `default` leaves
# MINIMAX_H3_STEP_CACHE unset (the tree's own default, which must reuse steps), `off` sets it to 0 (no cache).
#   e2e1013.sh <commit> <frames: 243> <part: a, t or b>      the plan is the one line of plan.<part> beside this file
# Python: the snapshot of <commit> under /home/smarton/fasth3/data/t1013/snap (setup1013.sh <commit>); binaries: #889's
# built tree, whose ttnn and tt_metal equal that commit: no new build. Kernel cache: /home/smarton/fasth3/data/t1013/jit,
# hard links to task 932's. Converted weights: /home/smarton/fasth3/data/t1013/dit_cache (setup1013.sh; no conversion).
# Output: /home/smarton/fasth3/data/t1013/e2e/<part>/ (gen_<tag>.json, <tag>.mp4, run.log, `complete`): clips and
# records only, no latents. Ends itself before 600 s (T1013_BUDGET 585); resumes from its out folder. Disk is checked
# by device-lint before the submit, not here (#804).
# Exit 0: pytest passed (clips may be left: the chain reads `complete` and submits it again); else failed.
set -o pipefail
COMMIT=${1:?commit}; FRAMES=${2:?frames}; PART=${3:?part}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1013; D=$P/t1013
B=$P/worktrees/t889
T0=$(date +%s); END=$((T0 + ${T1013_BUDGET:-585}))
[[ $PART =~ ^[a-z0-9]+$ ]] && [ -r $D/plan.$PART ] || { echo "[t1013] no plan for part $PART"; exit 3; }
PLAN=$(head -1 $D/plan.$PART)
[[ $PLAN =~ ^[a-z0-9]+:[a-z0-9]+:[0-9]+:[a-z0-9.]+(,[a-z0-9]+:[a-z0-9]+:[0-9]+:[a-z0-9.]+)*$ ]] || { echo "[t1013] bad plan $PLAN"; exit 3; }
want=$(git -C $B rev-parse "$COMMIT^{commit}") || { echo "[t1013] no commit $COMMIT"; exit 3; }
S=$R/snap/${want:0:9}
[ "$(cat $S/SNAP_HEAD 2>/dev/null)" = "$want" ] || { echo "[t1013] no snapshot of $want at $S"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "[t1013] ttnn or tt_metal in $B differ from $want"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$S:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset CI LTX_TRACED H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS \
  H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT \
  MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 \
  MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE \
  TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0
export TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
E=$R/dit_cache/minimax-h3
export H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1n.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
LEAF=$E/comfy_pruned_$(basename $H3_TRANSFORMER_FILE .safetensors)_$(stat -Lc %s $H3_TRANSFORMER_FILE)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
CASES=$R/cases
NEED="$H3_TRANSFORMER_FILE $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $LEAF/cache_dict.json"
NEED="$NEED $E/text_encoder $E/vae_decoder_t7_h16_w16_pxdenorm $E/vision_tower $CASES/cases.json $D/drive1013e.py $D/fasth3_ab.py $TT_METAL_CACHE"
for f in $NEED; do [ -r $f ] || { echo "[t1013] missing $f"; exit 3; }; done
OUT=$R/e2e/$PART; ID="${want:0:9} $FRAMES part=$PART plan=$(md5sum < $D/plan.$PART | cut -c1-12)"
mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
# an out folder belongs to one commit and one plan
if [ -e ARM ]; then [ "$(cat ARM)" = "$ID" ] || { echo "[t1013] $OUT holds '$(cat ARM)', this job is '$ID'"; exit 3; }; else echo "$ID" > ARM; fi
[ ! -e complete ] || { echo "[t1013] $OUT/complete exists: nothing to do"; echo "T1013_EXIT=0"; exit 0; }
export HOME=$OUT/home T1013_OUT=$OUT T1013_END=$((END - 30)) T1013_FRAMES=$FRAMES T1013_PLAN=$PLAN
export T1013_CASES=$CASES T1013_DIR=$D T1013_SAVE=1
got=$(python -c 'import models.tt_dit.pipelines.minimax_h3.policy as a; print(a.__file__)' 2>&1 | tail -1)
case "$got" in $S/*) ;; *) echo "[t1013] model code is not the snapshot's: $got"; exit 3;; esac
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$S/models/tt_dit/tests/models/minimax_h3/drive_t1013e.py
cp $D/drive1013e.py $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t1013] $ID job=${TT_DEVICE_MCP_JOB_TAG%%-*} host=$(hostname) code=$want build=$B $(date '+%F %T %Z')" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T1013|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $S/pytest.ini --rootdir=$S -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1013e 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
echo "[t1013] $ID rc=$prc passed=$ok complete=$([ -e complete ] && echo yes || echo no) $(date '+%F %T %Z')" | tee -a run.log
if [ $ok = 1 ]; then echo "T1013_EXIT=0"; exit 0; fi
echo "T1013_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T1013_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
