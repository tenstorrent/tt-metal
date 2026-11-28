#!/bin/bash
# t924 job script: one blx04 broker job (600 s, preemptable). Runs drive_t924.py once from the snapshot tree
# prep924.sh made, on task 772's built tree (same ttnn/tt_metal sources). The driver is resumable and ends itself
# before the job's time is up; pytest's own timeout and the wrapper are the two backstops behind it.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t924; C=/home/smarton/fasth3/data/t772
D=$P/t924; B=$P/worktrees/t772; W=$R/tree; MARK=$R/out/done
SOLW=/home/smarton/fasth3/data/t915/sol-h3-vae/sol_h3_vae.safetensors; LAT=/home/smarton/fasth3/data/t792/lat
T0=$(date +%s); END=$((T0 + ${T924_BUDGET:-570}))
want=$(cat $W/COMMIT) || exit 3
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "[t924] built tree differs from $want in ttnn/tt_metal"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$C/jit
unset H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT
for v in $(env | sed -n 's/^\(H3_SOL_[A-Z0-9_]*\|H3_VAE_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
for f in $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/vae $D/drive_t924.py \
  $D/fasth3_ab.py $SOLW $R/ref/done $LAT/c14_s0.pt $LAT/c14_s1.pt; do
  [ -r $f ] || { echo "[t924] missing $f"; exit 3; }
done
[ ! -e $MARK ] || { echo "T924_EXIT=0"; exit 0; }
OUT=$R/out/batch; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
export HOME=$OUT/home T924_OUT=$R/out T924_REF=$R/ref T924_LAT=$LAT T924_SOL_WEIGHTS=$SOLW T924_DIR=$D
export T924_DEADLINE=$((END - 40)) T924_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t924.py
cp $D/drive_t924.py $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t924] job $T924_JOB tree $want, $left s, $(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S PST')" | tee -a run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t924_sol 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
if [ $ok = 1 ]; then echo "T924_EXIT=0"; exit 0; fi
echo "T924_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)"
exit ${prc/#0/6}
