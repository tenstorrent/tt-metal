#!/bin/bash
# t864 blx04 broker job: 10Eros-Max as served (beta7, t648's converted cache), one model load, 6 s and 10 s clips:
# whole clips, then the same latents decoded with the base joining and the new one (test_t864_drive.py), on the
# snapshot prep864.sh made of the task head. Output: /home/smarton/fasth3/data/t864/out (results.jsonl, run.log,
# len<seconds>.ok). A rerun resumes: a length that passed is skipped. Ends itself before 600 s.
# Exit 0: both lengths passed; 7: out of time or a slow cold start, progress kept; else failed.
set -o pipefail
R=/home/smarton/fasth3/data/t864; D=/home/smarton/fasth3/tt-metal/tt-project/t864
W=$R/tree; B=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t764
HEAD_SHA=85dbe8f9fc41360b14773f9342ed0b6c7cfd467b
T0=$(date +%s); END=$((T0 + 570))
[ "$(cat $W/COMMIT 2>/dev/null)" = $HEAD_SHA ] || { echo "[t864] $W is not a snapshot of $HEAD_SHA"; exit 3; }
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t864_drive.py
cmp -s $D/test_t864_drive.py $DRV || { echo "[t864] driver in the snapshot is stale: run prep864.sh"; exit 3; }
git -C $B diff --quiet dd353bb06b04 -- ttnn tt_metal || { echo "[t864] built tree $B differs from dd353bb06b04"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset H3_SOL_ATTN H3_SOL_TAU MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP \
  MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS SLURM_JOB_ID \
  H3_VAE_ASSEMBLE_BESIDE_DECODE MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE TT_DIT_HOST_BUFFER_POOL_MB \
  TT_DIT_HOST_BUFFER_SPARES
for v in $(env | sed -n 's/^\(H3_SOL_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t648/dit_cache/eros MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
for f in $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $H3_TRANSFORMER_FILE $H3_TRANSFORMER_FILE.sha256ok; do
  [ -r $f ] || { echo "[t864] missing $f"; exit 3; }; done
OUT=$R/out
mkdir -p $OUT/home $R/tmp $TT_METAL_CACHE; cd $OUT || exit 3
[ -e len6.ok ] && [ -e len10.ok ] && { echo "[t864] both lengths already passed"; echo "T864_EXIT=0"; exit 0; }
left=$((END - $(date +%s)))
echo "[t864] host=$(hostname) head=$HEAD_SHA $(date -u '+%F %T') UTC" | tee -a run.log
( export HOME=$OUT/home T864_OUT=$OUT T864_DEADLINE=$((END - 40)) T864_JOB=$T0
  env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T864|PYTHONPATH)' | sort >> run.log
  timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
    --timeout=$((left - 15)) "$DRV" -k test_t864 2>&1 | tee run.last.log; exit ${PIPESTATUS[0]} ); prc=$?
cat run.last.log >> run.log
echo "[t864] rc=$prc len6=$([ -e len6.ok ] && echo 1 || echo 0) len10=$([ -e len10.ok ] && echo 1 || echo 0) lines=$(cat results.jsonl 2>/dev/null | wc -l) job_s=$(($(date +%s) - T0))" | tee -a run.log
RC=${prc/#0/6}
if [ -e len6.ok ] && [ -e len10.ok ] && [ "$prc" = 0 ]; then RC=0
elif [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log; then RC=7; echo "[t864] out of time, progress kept" | tee -a run.log
# a slow first run on cold kernel caches ends in pytest's timeout: the compiled kernels stay, a rerun goes on
elif [ $(($(date +%s) - T0)) -ge 150 ] && { [ "$prc" = 124 ] || [ "$prc" = 137 ] || grep -qE 'Timeout >[0-9.]+s|\+\+ Timeout \+\+' run.last.log; }; then
  RC=7; echo "[t864] timed out after a long run, caches kept" | tee -a run.log
else echo "[t864] did not pass" | tee -a run.log; fi
echo "T864_EXIT=$RC"; exit $RC
