#!/bin/bash
# t857 blx04 broker job (from t769/run769.sh): the one batched e2e check of the ltx-rt landing head of #769's matmul
# gains. One model load; the head's default, its three off switches and the middle arm run in the same process
# (test_t857_batch.py). Ends itself before 600 s (T857_BUDGET 570) and resumes from its out folder.
#   run857.sh <snap>      -> $R/out_<snap>/ (gen_*.json, the seed-0 mp4s, arm_*.json, load_*.json, complete)
# <snap>: a models/tt_dit snapshot from snap857.sh (the landing head).
# 10Eros-Max as sulphur serves it on 4x8: 8 steps, 1344x768, 243 frames, bucketed (MINIMAX_H3_DYNAMIC_LENGTH=0),
# untraced, dense bucket ladder. Plan, in run order (the spec's two arms first, the middle arm if it fits):
#   seed 0: default, off     each arm's first clip of the process (compiles programs): saved for the look, not timed
#   seed 1: default, off     warm
#   seed 0: mid              first clip of the arm, saved, not timed
#   seed 1: mid; seed 2: off, mid, default     warm
# Own kernel cache ($R/jit): a cached kernel's dependency list names the tree it was built in, so another tree's
# cache could serve kernels of older C++ sources.
set -o pipefail
SNAP=${1:?snapshot}
R=/home/smarton/fasth3/data/t857; D=/home/smarton/fasth3/tt-metal/tt-project/t857
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t857; S=$R/snap/$SNAP
T0=$(date +%s); END=$((T0 + ${T857_BUDGET:-570}))
[ -d $S/models/tt_dit ] || { echo "[t857] no snapshot $S"; exit 3; }
[ "$(cat $S/SNAP_BUILD)" = "$(cat $D/COMMIT.build)" ] || { echo "[t857] snapshot $SNAP is of build $(cat $S/SNAP_BUILD), the tree is built at $(cat $D/COMMIT.build)"; exit 3; }
git -C $W diff --quiet $(cat $S/SNAP_HEAD) -- . ':!models/tt_dit' ':!NOTES.md' || { echo "[t857] the worktree differs from snapshot $SNAP outside models/tt_dit"; exit 3; }
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so; do [ -r $f ] || { echo "[t857] missing $f"; exit 3; }; done
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$S:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset CI LTX_TRACED H3_SOL_ATTN H3_SOL_TAU MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP \
  MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS MINIMAX_H3_AGMM_MODE \
  MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 MINIMAX_H3_AGMM_PIN_5376_7168 \
  MINIMAX_H3_AGMM_PIN_7168_1344 H3_STEPS
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t648/dit_cache/eros MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export T857_CASES=/home/smarton/fasth3/data/t769/cases
for f in $MINIMAX_H3_MODEL_PATH/transformer $H3_TRANSFORMER_FILE $H3_TRANSFORMER_FILE.sha256ok $T857_CASES/cases.json; do
  [ -r $f ] || { echo "[t857] missing $f"; exit 3; }; done
export T857_PLAN='[{"frames": 243, "cases": ["ex1"], "seeds": [0], "arms": ["default", "off"], "save": true},
 {"frames": 243, "cases": ["ex1"], "seeds": [1], "arms": ["default", "off"]},
 {"frames": 243, "cases": ["ex1"], "seeds": [0], "arms": ["mid"], "save": true},
 {"frames": 243, "cases": ["ex1"], "seeds": [1, 2], "arms": ["default", "off", "mid"]}]'
OUT=$R/out_$SNAP; SRC=test_t857_batch.py
mkdir -p $OUT/home $R/tmp $TT_METAL_CACHE; cd $OUT || exit 3
[ ! -e complete ] || { echo "[t857] $OUT/complete exists: nothing to do"; echo "T857_EXIT=0"; exit 0; }
export HOME=$OUT/home T857_OUT=$OUT T857_END=$((END - 45))
got=$(python -c 'import models.tt_dit.models.transformers.minimax_h3.agmm_config as a; print(a.__file__)' 2>&1 | tail -1)
case "$got" in $S/*) ;; *) echo "[t857] model code is not the snapshot's: $got"; exit 3;; esac
T=$S/models/tt_dit/tests/models/minimax_h3
DRV=$T/$SRC; cp $D/$SRC $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t857] $SNAP host=$(hostname) head=$(cat $S/SNAP_HEAD) $(date '+%F %T %Z')" | tee -a run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $S/pytest.ini --rootdir=$S -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t857_batch 2>&1 | tee -a run.log; prc=${PIPESTATUS[0]}
echo "[t857] $SNAP rc=$prc done=$([ -e complete ] && echo yes || echo no) $(date '+%F %T %Z')" | tee -a run.log
echo "T857_EXIT=$prc"; exit $prc
