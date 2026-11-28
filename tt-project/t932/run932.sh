#!/bin/bash
# t932 blx04 broker job (from t880's run880.sh and t774's run774.sh): one model load, 10Eros-Max v1.0 Non-Turbo as
# sulphur serves it (/home/sulphur/models/v1/v1n.safetensors, read in place; 50 steps, bucketed, untraced, dense
# ladder), one clip length, the step cache off and on per clip (drive_t932.py). A rerun resumes after the clips kept.
#   run932.sh <frames: 158 or 243>
# Python: the snapshot of COMMIT.t932 under /home/smarton/fasth3/data/t932/snap (setup932.sh); binaries: #772's
# built tree, whose ttnn and tt_metal equal that commit: no new build. Kernel cache: #772's. Converted weights:
# /home/smarton/fasth3/data/t932/dit_cache (setup932.sh; no conversion).
# Output: /home/smarton/fasth3/data/t932/out/f<frames>/; job logs in its batch/.
# Ends itself before 600 s (T932_BUDGET 570). Disk is checked by device-lint before the submit, not here (#804).
# Exit 0: pytest passed (clips may be left: the chain reads the complete marker and submits it again); else failed.
set -o pipefail
FRAMES=${1:?frames}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t932; C=/home/smarton/fasth3/data/t772; D=$P/t932
B=$P/worktrees/t772
T0=$(date +%s); END=$((T0 + ${T932_BUDGET:-570}))
want=$(git -C $B rev-parse "$(cat $D/COMMIT.t932)^{commit}") || { echo "[t932] no commit $(cat $D/COMMIT.t932)"; exit 3; }
S=$R/snap/${want:0:9}
[ "$(cat $S/SNAP_HEAD 2>/dev/null)" = "$want" ] || { echo "[t932] no snapshot of $want at $S"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "[t932] ttnn or tt_metal in $B differ from $want"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$S:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$C/jit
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
CASES=/home/smarton/fasth3/data/t769/cases
NEED="$H3_TRANSFORMER_FILE $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $LEAF/cache_dict.json"
NEED="$NEED $E/text_encoder $E/vae_decoder_t7_h16_w16_pxdenorm $E/vision_tower $CASES/cases.json $D/drive_t932.py"
NEED="$NEED $S/models/tt_dit/models/transformers/minimax_h3/step_cache.py"
for f in $NEED; do [ -r $f ] || { echo "[t932] missing $f"; exit 3; }; done
O=$R/out/f$FRAMES
gens() { { ls $O/gen_*.json 2>/dev/null || true; } | wc -l; }
[ ! -e $O/complete ] || { echo "[t932] f$FRAMES is done already"; echo "T932_EXIT=0"; exit 0; }
OUT=$O/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T932_FRAMES=$FRAMES T932_OUT=$O T932_CASES=$CASES
export T932_END=$((END - 45)) T932_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
got=$(python -c 'import models.tt_dit.models.transformers.minimax_h3.step_cache as a; print(a.__file__)' 2>&1 | tail -1)
case "$got" in $S/*) ;; *) echo "[t932] model code is not the snapshot's: $got"; exit 3;; esac
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$S/models/tt_dit/tests/models/minimax_h3/drive_t932.py
cp $D/drive_t932.py $DRV; trap 'rm -f $DRV' EXIT
g0=$(gens); left=$((END - $(date +%s)))
echo "[t932] frames=$FRAMES job=$T932_JOB host=$(hostname) code=$want build=$B $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T932|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $S/pytest.ini --rootdir=$S -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t932 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
g1=$(gens)
echo "[t932] f$FRAMES rc=$prc passed=$ok gens $g0 -> $g1 done=$([ -e $O/complete ] && echo yes || echo no)" | tee -a run.log
# a passed pytest with clips left is a clean end (out of time): the chain reads the complete marker and submits again
if [ $ok = 1 ]; then echo "T932_EXIT=0"; exit 0; fi
echo "T932_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T932_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
