#!/bin/bash
# t773 blx04 broker job: 10Eros-Max with Sol-Attn on, one unit per job (test_t773_drive.py).
#   run773.sh <unit>     units: see the case below
# Built tree (read only): worktrees/t764 (ttnn, libs, kernels). Python under test: worktrees/t773run, pinned by
# COMMIT.t773run. Weights load from t648's converted 10Eros cache; a job ends before 600 s (T773_BUDGET 570).
set -o pipefail
U=${1:?unit}; R=/home/smarton/fasth3/data/t773; D=/home/smarton/fasth3/tt-metal/tt-project/t773
B=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t764; W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t773run
T0=$(date +%s); END=$((T0 + ${T773_BUDGET:-570}))
export T773_PLAN=sol,pre2x,route2x,pool2x,gather2x T773_ROUNDS=2 T773_HELD=2 T773_SEED=0 T773_PROMPT=fox T773_STEPS=9
export T773_MASK_LAYERS=all T773_MASK_S=40 T773_QK_LAYERS=0,12,24,36,48 T773_QK_S=70
case $U in
  time-243) FRAMES=243; export T773_MASK_LAYERS=0,1,12,13,24,25,36,37,48,49 T773_MASK_S=25 T773_QK_LAYERS= T773_QK_S=0;;
  time-158) FRAMES=158; export T773_ROUNDS=3;;
  dump-158-city) FRAMES=158; export T773_PROMPT=city T773_ROUNDS=0 T773_HELD=0;;
  dump-158-kitchen) FRAMES=158; export T773_PROMPT=kitchen T773_ROUNDS=0 T773_HELD=0;;
  dump-158-fox1) FRAMES=158; export T773_SEED=1 T773_ROUNDS=0 T773_HELD=0;;
  dump-243-city) FRAMES=243; export T773_PROMPT=city T773_ROUNDS=0 T773_HELD=0 T773_MASK_S=80 T773_QK_LAYERS=0,24,48 T773_QK_S=60;;
  det-158) FRAMES=158; export T773_EXTRA=1 T773_PLAN=dense,sol,hostdelay T773_QK_LAYERS= T773_QK_S=0;;
  *) echo "[t773] bad unit $U"; exit 3;; esac
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 93 ] || { echo "[t773] /home at ${use}%"; exit 5; }
gb=$(timeout 120 du -sxBG /home/smarton/fasth3/data | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 800 ] || { echo "[t773] ~/fasth3/data ${gb}G"; exit 5; }
for p in "$W $D/COMMIT.t773run" "$B $D/../t764/COMMIT.t764"; do set -- $p; want=$(cat $2); have=$(git -C $1 rev-parse HEAD)
  [ "$want" = "$have" ] || { echo "[t773] $1 at $have, expected $want"; exit 3; }; done
[ -z "$(git -C $W status --porcelain | grep -v test_t773_drive.py)" ] || { echo "[t773] $W is not clean"; exit 3; }
have=$(git -C $W rev-parse HEAD)
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset H3_SOL_ATTN H3_SOL_TAU MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY \
  MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t648/dit_cache/eros MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export T773_FRAMES=$FRAMES T773_DEADLINE=$((END - 45)) T773_DUMP_DIR=$R/dump/$U
T=$W/models/tt_dit/tests/models/minimax_h3; DRV=$T/test_t773_drive.py
for f in $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $H3_TRANSFORMER_FILE \
    $H3_TRANSFORMER_FILE.sha256ok $R/jit.copied; do
  [ -r $f ] || { echo "[t773] missing $f"; exit 3; }; done
OUT=$R/out_$U; rm -rf $OUT $T773_DUMP_DIR; mkdir -p $OUT/home $R/tmp $T773_DUMP_DIR; cd $OUT || exit 3
export HOME=$OUT/home T773_OUT=$OUT
cp $D/test_t773_drive.py $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t773] unit=$U frames=$FRAMES host=$(hostname) commit=$have built=$(cat $D/../t764/COMMIT.t764) $(date -u '+%F %T') UTC" | tee run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T773|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t773_eros 2>&1 | tee -a run.log; prc=${PIPESTATUS[0]}
echo "[t773] unit $U rc=$prc" | tee -a run.log
if [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.log; then echo "T773_EXIT=0"; exit 0; fi
echo "[t773] unit $U did not pass" | tee -a run.log; echo "T773_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
